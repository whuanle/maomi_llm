using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

/// <summary>Frozen OPUS en-zh computation: encoder, one decoder input token per yield, then publication.</summary>
public sealed class MarianTranslationProgram : InferenceProgram<string, MarianTranslationResult>
{
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly int _maxTokens;
    private readonly CpuScheduler _scheduler;
    private readonly int _workers;
    private readonly bool _packDecoder;
    private readonly bool _batchVocabulary;
    private readonly ITranslationTrace? _trace;
    public MarianTranslationProgram(LoadedModel model, MarianTranslationSessionOptions? options = null)
        : this(model, options ?? new(), null) { }
    internal MarianTranslationProgram(LoadedModel model, MarianTranslationSessionOptions options, ITranslationTrace? trace)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentOutOfRangeException.ThrowIfNegative(options.RetainedKvBlocks);
        RetainedKvBlocks = options.RetainedKvBlocks;
        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxProjectionThreads, 1);
        _scheduler = model.CpuScheduler;
        _workers = model.Kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_scheduler.MaxConcurrency, options.MaxProjectionThreads) : 1;
        if (options.MaxNewTokens is < 1 or > 160) throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be 1..160.");
        if (model.Descriptor.ValidatedProfile is not MarianProfile profile)
            throw new EngineException(EngineError.UnsupportedProfile, "The loaded model belongs to another adapter.", "maomi.profile");
        Adapter = profile.Adapter;
        _packDecoder = profile.PackDecoder;
        _batchVocabulary = profile.BatchVocabulary && trace is null;
        _modelId = model.InstanceId; _kernels = model.Kernels; _maxTokens = options.MaxNewTokens; _trace = trace;
    }
    internal MarianAdapter Adapter { get; }
    internal int RetainedKvBlocks { get; }
    private bool BatchDecoder => _batchVocabulary && _workers == 1;
    public override int WorkspaceBytes => MarianBuffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    // Cross KV: 6 layers * K/V * 512 source * 512 channels * F32 = 12 MiB.
    // The existing conservative 16 MiB tokenizer/managed allowance includes source IDs,
    // decoder IDs, pending output snapshots and operation/array headers. No encoder state survives a yield.
    public override long OperationStateBytes => 12 * 1024 * 1024 + 16 * 1024 * 1024 +
        (_batchVocabulary ? MarianVocabularyBatch.RequestBytes : 0) +
        (BatchDecoder ? DecoderBatch.RequestBytes(6) : 0);
    public override long GetInputBytes(string input)
    { ArgumentNullException.ThrowIfNull(input); return checked(24L + input.Length * 2L); }
    public override InferenceOperation<MarianTranslationResult> CreateOperation(string input)
    { ArgumentNullException.ThrowIfNull(input); return new Operation(this, input); }

    internal sealed class Operation(MarianTranslationProgram program, string input) : InferenceOperation<MarianTranslationResult>
    {
        private readonly MarianParallelProjection? _parallel = program._workers > 1
            ? new(program._scheduler, program._workers, program._kernels) : null;
        private readonly CompactDecoderProjection? _packed = program._packDecoder
            ? new(program._scheduler, program._workers) : null;
        private MarianVocabularyBatch.Request? _vocabulary;
        private bool _awaitingToken;
        private DecoderBatch.Row? _row;
        private string? _input = input;
        private int[]? _source;
        private TranslationKvBuffer? _cross;
        private readonly List<int> _generated = new(161) { 65000 };
        private Stage _stage;
        private bool _limit;
        private enum Stage { Encoder, Decoder, Publish, Disposed }
        public override InferenceStep<MarianTranslationResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.ModelInstanceId != program._modelId || context.Profile is not MarianProfile || !context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Marian requires its validated model and F32 self KV session.", "inference");
            if (_stage == Stage.Disposed) throw new ObjectDisposedException(nameof(Operation));
            if (_stage == Stage.Encoder && context.Cache.BaseTokenCount != 0)
                throw new InvalidOperationException("Each translation requires an empty sequence. Reset the idle session before submitting a new source.");
            InferenceStep<MarianTranslationResult> result = default;
            var state = new StepState(context, this, program, cancellationToken, ref result);
            context.WithConstants(static (MarianConstants constants, StepState s) =>
                s.Context.WithWorkspace(0, MarianBuffers.Bytes, static (arena, inner) =>
                {
                    var s = inner.State; var operation = s.Operation; var tokenizer = inner.Constants.Tokenizer;
                    if (operation._stage == Stage.Encoder)
                    {
                        operation._source = tokenizer.Encode(operation._input!, s.Ct); operation._input = null;
                        s.Program._trace?.Tokens(operation._source);
                        operation._cross = new(checked(operation._source.Length * 512 * 12));
                        var math = new MarianModel(s.Context, s.Program._kernels, operation._cross, operation._parallel);
                        math.Encode(arena, operation._source, s.Program._trace, s.Ct);
                        s.Program._trace?.Checkpoint(MarianTranslationCheckpoint.AfterEncoder, 0);
                        s.Ct.ThrowIfCancellationRequested(); operation._stage = Stage.Decoder;
                        s.Result = InferenceStep<MarianTranslationResult>.Yield(); return;
                    }
                    if (operation._stage == Stage.Decoder)
                    {
                        int step = operation._generated.Count - 1;
                        var math = new MarianModel(s.Context, s.Program._kernels, operation._cross!,
                            operation._parallel, operation._packed, inner.Constants.Packed);
                        if (s.Program._batchVocabulary)
                            operation._vocabulary ??= inner.Constants.Vocabulary!.Open(s.Program._scheduler, s.Program._workers);
                        int next;
                        if (operation._awaitingToken)
                            next = math.CompleteVocabulary(arena, operation._vocabulary!, s.Ct);
                        else if (s.Program.BatchDecoder && (operation._vocabulary!.Owner.HasBacklog(s.Program._scheduler.MaxConcurrency) ||
                            operation._row is { Status: not DecoderBatch.Stage.New }))
                        {
                            operation._row ??= new(inner.Constants.Decoder!, operation._cross!, operation._source!.Length, 6);
                            next = math.DecodeBatch(arena, operation._row, operation._generated[^1], step, operation._vocabulary, s.Ct);
                            if (next == DecoderBatch.Pending)
                            {
                                s.Result = InferenceStep<MarianTranslationResult>.Yield();
                                return;
                            }
                        }
                        else
                            next = math.Decode(arena, operation._generated[^1], step, operation._source!.Length,
                                s.Program._trace, s.Ct, operation._vocabulary);
                        operation._awaitingToken = next == MarianVocabularyBatch.Pending;
                        if (operation._awaitingToken)
                        {
                            s.Result = InferenceStep<MarianTranslationResult>.Yield();
                            return;
                        }
                        if (step == 1 && s.Program._trace is not null)
                            math.TraceFullSecondStep(arena, operation._generated[1], operation._source!.Length, s.Program._trace, s.Ct);
                        if (step == s.Program._maxTokens - 1) { operation._limit = true; next = 0; }
                        operation._generated.Add(next);
                        s.Program._trace?.Checkpoint(MarianTranslationCheckpoint.AfterDecoder, step + 1);
                        s.Ct.ThrowIfCancellationRequested();
                        if (next == 0) operation._stage = Stage.Publish;
                        // Streaming deltas are decimal sampled token IDs, including EOS, not incremental text.
                        s.Result = InferenceStep<MarianTranslationResult>.Yield(next.ToString(System.Globalization.CultureInfo.InvariantCulture)); return;
                    }
                    string text = tokenizer.Decode(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(operation._generated));
                    var output = new MarianTranslationResult(text, operation._generated, operation._source!.Length,
                        operation._generated.Count - 1, operation._limit);
                    s.Program._trace?.Checkpoint(MarianTranslationCheckpoint.BeforePublish, operation._generated.Count - 1);
                    s.Ct.ThrowIfCancellationRequested(); s.Result = InferenceStep<MarianTranslationResult>.Complete(output);
                }, new ConstantState(constants, s)), state);
            return result;
        }
        public override void Dispose()
        {
            _row?.Dispose();
            _vocabulary?.Dispose();
            _vocabulary = null;
            _input = null; _source = null;
            _cross?.Dispose();
            _cross = null; _generated.Clear(); _stage = Stage.Disposed;
            program._trace?.Checkpoint(MarianTranslationCheckpoint.Disposed, 0);
        }
    }
    internal readonly ref struct StepState(InferenceContext context, Operation operation, MarianTranslationProgram program,
        CancellationToken ct, ref InferenceStep<MarianTranslationResult> result)
    {
        internal readonly InferenceContext Context = context;
        internal readonly Operation Operation = operation;
        internal readonly MarianTranslationProgram Program = program;
        internal readonly CancellationToken Ct = ct;
        internal readonly ref InferenceStep<MarianTranslationResult> Result = ref result;
    }
    internal readonly ref struct ConstantState(MarianConstants constants, StepState state)
    { internal readonly MarianConstants Constants = constants; internal readonly StepState State = state; }
}
