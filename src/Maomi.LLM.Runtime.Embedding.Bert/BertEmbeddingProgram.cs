using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

/// <summary>Single cooperative native BERT encoder step. This is not the future Core graph interpreter.</summary>
public class BertEmbeddingProgram : InferenceProgram<string, EmbeddingResult>
{
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler _scheduler;
    private readonly int _threads;
    private readonly ModelInstanceId _modelId;
    private readonly BertEmbeddingOptions _options;
    private readonly string _prefix;
    private readonly uint[]? _continuationPairs;
    private readonly IBertEmbeddingObserver? _observer;
    public BertEmbeddingDefinition Definition { get; }
    protected BertEmbeddingProgram(LoadedModel model, string family, BertEmbeddingOptions? options,
        string prefix, IBertEmbeddingObserver? observer = null)
    {
        ArgumentNullException.ThrowIfNull(model); ArgumentNullException.ThrowIfNull(prefix);
        if (model.Descriptor.ValidatedProfile is not BertEmbeddingProfile profile || profile.Definition.Family != family)
            throw new EngineException(EngineError.UnsupportedProfile, "Loaded model belongs to another embedding family.", "profile");
        _options = options ?? new();
        ArgumentOutOfRangeException.ThrowIfLessThan(_options.MaxProjectionThreads, 1);
        _scheduler = model.CpuScheduler;
        _threads = model.Kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_options.MaxProjectionThreads, _scheduler.MaxConcurrency) : 1;
        if (!Enum.IsDefined(_options.Role)) throw new ArgumentOutOfRangeException(nameof(options));
        if (prefix.Length > 256) throw new ArgumentException("Prefix exceeds the bounded family instruction size.", nameof(prefix));
        _prefix = prefix; _observer = observer; _kernels = model.Kernels; _modelId = model.InstanceId;
        Definition = profile.Definition;
        _continuationPairs = profile.ContinuationPairs;
        _fullPlan = profile.Plan;
        _mediumPlan = BertWorkspace.Plan(256, Definition.HiddenSize, Definition.IntermediateSize, BertEmbeddingDefinition.MaxTokens);
        _queryPlan = BertWorkspace.Plan(192, Definition.HiddenSize, Definition.IntermediateSize, BertEmbeddingDefinition.MaxTokens);
        _shortPlan = BertWorkspace.Plan(128, Definition.HiddenSize, Definition.IntermediateSize, BertEmbeddingDefinition.MaxTokens);
    }
    internal ModelInstanceId ModelId => _modelId;
    internal CpuKernelDispatch Kernels => _kernels;
    internal bool RejectTruncation => _options.RejectTruncation;
    internal string Render(string input, CancellationToken ct)
    {
        // Check the original bound before allocating any role instruction.
        if (_prefix.Length == 0) return input;
        BertWordPieceTokenizer.ValidateInput(input, ct);
        return string.Concat(_prefix, input);
    }
    internal BertParallelProjection? Parallel(int count, bool packed = false) =>
        BertHelpers.TryCreateForInput(_scheduler, _kernels, _threads, count, packed, out var queue)
            ? new BertParallelProjection(_scheduler, _kernels, _threads, Definition, queue, packed) : null;

    private readonly ExecutionPlan _fullPlan, _mediumPlan, _queryPlan, _shortPlan;
    private ExecutionPlan SelectPlan(string input)
    {
        int bound = BertWorkspace.TokenUpperBound(input, _prefix, 256, _continuationPairs);
        if (bound <= 128) return _shortPlan;
        if (bound <= 192) return _queryPlan;
        return bound <= 256 ? _mediumPlan : _fullPlan;
    }
    public override int GetWorkspaceBytes(string input) => SelectPlan(input).PeakWorkspaceBytes;
    public override int WorkspaceBytes => _fullPlan.PeakWorkspaceBytes;
    public override long OperationStateBytes => 16 * 1024 * 1024;
    public override long GetInputBytes(string input)
    { ArgumentNullException.ThrowIfNull(input); return checked(24L + input.Length * 2L); }
    public override InferenceOperation<EmbeddingResult> CreateOperation(string input)
    { ArgumentNullException.ThrowIfNull(input); return new Operation(this, input); }
    internal sealed class Operation(BertEmbeddingProgram program, string input) : InferenceOperation<EmbeddingResult>
    {
        public override InferenceStep<EmbeddingResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._modelId || context.HasCache || context.Profile is not BertEmbeddingProfile)
                throw new EngineException(EngineError.UnsupportedProfile, "Program requires its model instance and no KV cache.", "inference");
            string text = program.Render(input, cancellationToken);
            EmbeddingResult? output = null;
            var state = new RunState(context, program, program.SelectPlan(input), text, cancellationToken, ref output);
            context.WithConstants(static (BertEmbeddingConstants constants, RunState s) =>
                s.Context.WithWorkspace(0, s.Plan.PeakWorkspaceBytes, static (bytes, inner) =>
                {
                    var run = inner.Run; var constants = inner.Constants;
                    Span<int> ids = MemoryMarshal.Cast<byte, int>(bytes.Slice(run.Plan.Buffers[15].Offset, 512 * 4));
                    int count = constants.Tokenizer.Encode(run.Input, ids, run.Program._options.RejectTruncation, out bool truncated, run.Ct);
                    run.Program._observer?.Tokens(ids[..count], truncated);
                    var program = run.Program;
                    BertModel math = new(run.Context, program._kernels, constants.Packed,
                        program.Parallel(count, constants.Packed is not null));
                    math.Forward(bytes, ids[..count], run.Program._observer, run.Plan, run.Ct);
                    var snapshot = new EmbeddingResult(math.Buffer(bytes, run.Plan, 16, run.Program.Definition.HiddenSize), count, truncated);
                    run.Ct.ThrowIfCancellationRequested(); run.Output = snapshot;
                }, new ConstantState(constants, s)), state);
            return InferenceStep<EmbeddingResult>.Complete(output ?? throw new InvalidOperationException("No embedding output."));
        }
    }
    internal readonly ref struct ConstantState(BertEmbeddingConstants constants, RunState run)
    { internal readonly BertEmbeddingConstants Constants = constants; internal readonly RunState Run = run; }
    internal readonly ref struct RunState(InferenceContext context, BertEmbeddingProgram program, ExecutionPlan plan, string input,
        CancellationToken ct, ref EmbeddingResult? output)
    {
        internal readonly ExecutionPlan Plan = plan;
        internal readonly InferenceContext Context = context;
        internal readonly BertEmbeddingProgram Program = program;
        internal readonly string Input = input;
        internal readonly CancellationToken Ct = ct;
        internal readonly ref EmbeddingResult? Output = ref output;
    }
}
