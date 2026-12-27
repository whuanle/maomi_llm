using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

/// <summary>Stateless MiniLM computation. Core owns the lease, CPU admission and scratch.
/// This single cooperative step preserves the existing arithmetic; it is not a graph executor.</summary>
public sealed class MiniLmEmbeddingProgram : InferenceProgram<string, EmbeddingResult>
{
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler? _scheduler;
    private readonly ModelInstanceId _modelId;
    private readonly EmbeddingSessionOptions _options;
    private readonly IEmbeddingTrace? _trace;
    private readonly IEmbeddingCheckpoint? _checkpoint;
    private readonly uint[] _continuationPairs;

    public MiniLmEmbeddingProgram(LoadedModel model, EmbeddingSessionOptions? options = null)
        : this(model, options, null, null) { }

    internal MiniLmEmbeddingProgram(LoadedModel model, EmbeddingSessionOptions? options,
        IEmbeddingTrace? trace, IEmbeddingCheckpoint? checkpoint)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.Descriptor.ValidatedProfile is not BertProfile profile)
            throw new EngineException(EngineError.UnsupportedProfile, "The loaded model belongs to another adapter.", "maomi.profile");
        _continuationPairs = profile.ContinuationPairs;
        _modelId = model.InstanceId; _kernels = model.Kernels; _options = options ?? new(); _trace = trace; _checkpoint = checkpoint;
        if (_kernels.Mode == CpuKernelMode.Avx2 && model.CpuScheduler.MaxConcurrency > 1)
            _scheduler = model.CpuScheduler;
    }

    private static readonly ExecutionPlan ShortPlan = BertWorkspace.Plan(96, 384, 1536, BertProfile.MaxTokens);
    private ExecutionPlan SelectPlan(string input) =>
        BertWorkspace.TokenUpperBound(input, "", 96, _continuationPairs) <= 96 ? ShortPlan : BertBuffers.Plan;
    public override int GetWorkspaceBytes(string input) => SelectPlan(input).PeakWorkspaceBytes;
    public override int WorkspaceBytes => BertBuffers.CapacityBytes;
    // Preserve the former conservative 16 MiB tokenizer/managed temporary allowance, including
    // operation headers and the pending owned vector. This is transient task state, not idle session memory.
    public override long OperationStateBytes => 16 * 1024 * 1024;
    public override long GetInputBytes(string input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return checked(24L + input.Length * 2L);
    }
    public override InferenceOperation<EmbeddingResult> CreateOperation(string input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return new Operation(this, input);
    }

    internal sealed class Operation(MiniLmEmbeddingProgram program, string input) : InferenceOperation<EmbeddingResult>
    {
        public override InferenceStep<EmbeddingResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._modelId || context.Profile is not BertProfile || context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "MiniLM requires its validated profile and no KV cache.", "inference");
            EmbeddingResult? output = null;
            var state = new RunState(context, program, input, cancellationToken, ref output);
            context.WithConstants(static (BertConstants constants, RunState s) =>
                s.Context.WithWorkspace(0, s.Plan.PeakWorkspaceBytes, static (bytes, inner) =>
                {
                    var run = inner.Run; var constants = inner.Constants;
                    Span<int> ids = MemoryMarshal.Cast<byte, int>(bytes.Slice(run.Plan.Buffers[15].Offset, 256 * 4));
                    int count = constants.Tokenizer.Encode(run.Input, ids, run.Program._options.RejectTruncation, out bool truncated, run.Ct);
                    run.Program._trace?.Tokens(ids[..count], truncated);
                    var cpu = run.Program._scheduler;
                    var parallel = cpu != null && BertHelpers.TryCreateForInput(cpu, run.Program._kernels,
                        Math.Min(4, cpu.MaxConcurrency), count, constants.Packed is not null, out var queue)
                        ? new MiniLmParallelProjection(cpu, run.Program._kernels, queue, constants.Packed is not null) : null;
                    BertModel math = new(run.Context, run.Program._kernels, constants.Packed, parallel);
                    math.Forward(bytes, ids[..count], run.Program._trace, run.Plan, run.Ct);
                    var snapshot = new EmbeddingResult(math.Buffer(bytes, run.Plan, 16, 384), count, truncated);
                    run.Program._checkpoint?.Visit(EmbeddingCheckpoint.BeforePublish);
                    run.Ct.ThrowIfCancellationRequested(); run.Output = snapshot;
                }, new ConstantState(constants, s)), state);
            return InferenceStep<EmbeddingResult>.Complete(output ?? throw new InvalidOperationException("No MiniLM result."));
        }
    }
    internal readonly ref struct ConstantState(BertConstants constants, RunState run)
    { internal readonly BertConstants Constants = constants; internal readonly RunState Run = run; }
    internal readonly ref struct RunState(InferenceContext context, MiniLmEmbeddingProgram program, string input,
        CancellationToken ct, ref EmbeddingResult? output)
    {
        internal readonly ExecutionPlan Plan = program.SelectPlan(input);
        internal readonly InferenceContext Context = context;
        internal readonly MiniLmEmbeddingProgram Program = program;
        internal readonly string Input = input;
        internal readonly CancellationToken Ct = ct;
        internal readonly ref EmbeddingResult? Output = ref output;
    }
}
