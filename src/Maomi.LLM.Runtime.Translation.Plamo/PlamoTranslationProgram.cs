using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Core task program with explicit causal prefill, incremental decoder and publication fragments.</summary>
/// <remarks>Use the family factory. Manual composition requires token-major Float32 self KV with exactly
/// 16 layers, one KV head, width 128 and capacity at least 512+MaxNewTokens-1. The cache layout cannot
/// be introspected here. Each independent request must begin with an empty sequence; reset only idle sessions.
/// Prefill is one cooperative fragment; thereafter every complete decoder input yields. Kernels check cancellation
/// within bounded loops; the runtime does not preempt a running fragment.</remarks>
public sealed partial class PlamoTranslationProgram : InferenceProgram<PlamoTranslationRequest, PlamoTranslationResult>
{
    private readonly PlamoProfile _profile;
    private readonly PlamoWeights _weights;
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler _scheduler;
    private readonly int _projectionThreads;
    private readonly int _maxTokens;
    private readonly IPlamoTrace? _trace;
    public PlamoTranslationProgram(LoadedModel model, PlamoTranslationSessionOptions? options = null)
        : this(model, options ?? new(), null) { }
    internal PlamoTranslationProgram(LoadedModel model, PlamoTranslationSessionOptions options, IPlamoTrace? trace)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentOutOfRangeException.ThrowIfNegative(options.RetainedKvBlocks);
        RetainedKvBlocks = options.RetainedKvBlocks;
        if (options.MaxNewTokens is < 1 or > MaximumNewTokens)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be 1..160, including EOS.");
        _profile = model.Descriptor.ValidatedProfile as PlamoProfile ??
            throw new EngineException(EngineError.UnsupportedProfile, "Plamo requires its validated model profile.", "profile");
        _modelId = model.InstanceId; _weights = new(_profile); _kernels = model.Kernels;
        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxProjectionThreads, 1);
        _scheduler = model.CpuScheduler;
        _projectionThreads = _kernels.UsesFma && _kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_scheduler.MaxConcurrency, options.MaxProjectionThreads) : 1;
        _maxTokens = options.MaxNewTokens; _trace = trace;
    }
    internal int RetainedKvBlocks { get; }
    public override int WorkspaceBytes => PlamoBuffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    // Conservative managed peak: bounded raw/formatted strings, scalar unigram-DP state,
    // temporaries, source/prompt ID arrays, history <=672, decode/output construction overlap and operation.
    // No activations or KV arrays are retained outside Core workspace/cache.
    public override long OperationStateBytes => 32L * 1024 * 1024;
    internal int CacheCapacity => MaximumPromptTokens + _maxTokens - 1;
    public override long GetInputBytes(PlamoTranslationRequest input)
    {
        ArgumentNullException.ThrowIfNull(input); ArgumentNullException.ThrowIfNull(input.Source);
        ArgumentNullException.ThrowIfNull(input.TargetLanguage);
        if (input.Source.Length > MaximumRawBytes || input.TargetLanguage.Length > 32 || input.SourceLanguage?.Length > 32)
            throw new ArgumentException("PLaMo input exceeds bounded raw/language length.", nameof(input));
        long bytes = 40 + StringBytes(input.Source);
        if (input.SourceLanguage is not null && !ReferenceEquals(input.Source, input.SourceLanguage)) bytes += StringBytes(input.SourceLanguage);
        if (!ReferenceEquals(input.Source, input.TargetLanguage) && !ReferenceEquals(input.SourceLanguage, input.TargetLanguage))
            bytes += StringBytes(input.TargetLanguage);
        return bytes;
        static long StringBytes(string value) => (22L + 2L * value.Length + 7) & ~7L;
    }
    public override InferenceOperation<PlamoTranslationResult> CreateOperation(PlamoTranslationRequest input) =>
        new Operation(this, input ?? throw new ArgumentNullException(nameof(input)));

    private ParallelAttention? CreateAttention() => _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, _kernels, PlamoModel.AttendRows) : null;
    private QuantizedMatrices? CreateQuantProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 ? null :
        new(_scheduler, _projectionThreads, _kernels, _profile.EncodingKind, _profile.Tensors);

    private Bf16ParallelProjection? CreateProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 && _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, segmented: true, minimumMacs: 1536 * 2048) : null;

    private enum Stage { Prefill, Decoder, Publish, Disposed }
    internal sealed class Operation(PlamoTranslationProgram program, PlamoTranslationRequest request)
        : InferenceOperation<PlamoTranslationResult>
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();
        private PlamoTranslationRequest? _request = request;
        private readonly List<int> _history = new(MaximumPromptTokens + program._maxTokens);
        private int _sourceCount, _inputCount;
        private bool _limit;
        private Stage _stage;
        public override InferenceStep<PlamoTranslationResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_stage == Stage.Disposed, this);
            if (context.ModelInstanceId != program._modelId || !ReferenceEquals(context.Profile, program._profile) || !context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Plamo requires the bound model and family self KV session.", "inference");
            if (_stage == Stage.Prefill && context.Cache.ValidTokenCount != 0)
                throw new InvalidOperationException("Reset the idle Plamo session before an independent translation.");
            InferenceStep<PlamoTranslationResult> result = default;
            var state = new StepState(this, context, cancellationToken, ref result);
            context.WithConstants(static (PlamoConstants constants, StepState step) =>
            {
                if (step.Operation._stage == Stage.Publish) step.Result = step.Operation.Publish(constants, step);
                else step.Context.WithWorkspace(0, PlamoBuffers.Bytes, static (arena, state) =>
                    state.Step.Result = state.Step.Operation.Forward(new(arena), state.Constants, state.Step), new ForwardState(constants, step));
            }, state);
            return result;
        }

        private InferenceStep<PlamoTranslationResult> Forward(PlamoBuffers buffers, PlamoConstants constants, StepState step)
        {
            var ct = step.Token;
            var model = new PlamoModel(step.Context, program._kernels, program._weights, constants, buffers, program._trace, ct, _parallel, _attention, _quant);
            Stage completedStage = _stage;
            if (_stage == Stage.Prefill)
            {
                Checkpoint(PlamoCheckpoint.BeforePrefill, 0, ct);
                var request = _request!;
                var encoded = constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage, program._maxTokens, ct);
                _request = null; _sourceCount = encoded.SourceIds.Length; _inputCount = encoded.InputIds.Length;
                _history.AddRange(encoded.InputIds);
                program._trace?.Tokens(encoded.InputIds);
                // Do not retain the rendered prompt or source IDs across the fragment.
                model.Forward(encoded.InputIds, 0, tracePrefix: "prefill");
                _stage = Stage.Decoder;
            }
            else
            {
                Span<int> input = stackalloc int[1] { _history[^1] };
                int generatedCount = _history.Count - _inputCount;
                model.Forward(input, step.Context.Cache.ValidTokenCount, tracePrefix: generatedCount == 1 ? "cached.second" : null);
            }
            // Select from cached logits before diagnostic recomputation reuses the scratch.
            bool comparePrefix = completedStage == Stage.Decoder && _history.Count - _inputCount == 1
                && program._trace?.CaptureValues == true;
            if (comparePrefix) program._trace!.Values("diagnostic.cached.logits", buffers.Logits);
            int next = Select(buffers.Logits, ct);
            if (comparePrefix)
            {
                model.Forward(CollectionsMarshal.AsSpan(_history), 0, writeCache: false);
                program._trace!.Values("fullPrefix.second.logits", buffers.Logits);
            }
            if (_history.Count - _inputCount == program._maxTokens - 1) { _limit = true; next = EndId; }
            _history.Add(next);
            Checkpoint(PlamoCheckpoint.AfterForward, _history.Count - _inputCount, ct);
            program._trace?.Step(step.Context.TaskId, completedStage.ToString(), step.Context.Cache.ValidTokenCount);
            ct.ThrowIfCancellationRequested();
            if (next is EndId or 16) _stage = Stage.Publish;
            return InferenceStep<PlamoTranslationResult>.Yield(next.ToString(CultureInfo.InvariantCulture));
        }
        private InferenceStep<PlamoTranslationResult> Publish(PlamoConstants constants, StepState step)
        {
            if (program._trace is { } trace)
            {
                Span<int> ids = stackalloc int[step.Context.Cache.ValidTokenCount];
                step.Context.Cache.ReadTokenIds(0, ids); trace.CachedInputs(ids);
            }
            step.Token.ThrowIfCancellationRequested();
            var text = constants.Tokenizer.Decode(_history.Skip(_inputCount));
            step.Token.ThrowIfCancellationRequested();
            var output = new PlamoTranslationResult(text, _history, _sourceCount, _inputCount, _limit, step.Context.Cache.ValidTokenCount);
            Checkpoint(PlamoCheckpoint.BeforePublish, output.GeneratedTokenCount, step.Token);
            return InferenceStep<PlamoTranslationResult>.Complete(output);
        }
        private void Checkpoint(PlamoCheckpoint checkpoint, int index, CancellationToken ct)
        { program._trace?.Checkpoint(checkpoint, index); ct.ThrowIfCancellationRequested(); }
        public override void Dispose()
        {
            if (_stage == Stage.Disposed) return;
            _stage = Stage.Disposed; _request = null; _history.Clear();
            program._trace?.Checkpoint(PlamoCheckpoint.Disposed, 0);
        }
    }
    internal static int Select(ReadOnlySpan<float> logits, CancellationToken ct)
    {
        int best = 0; float maximum = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(logits[i])) throw new ArithmeticException("Nonfinite PLaMo logit.");
            if (logits[i] > maximum) { maximum = logits[i]; best = i; }
        }
        return best;
    }
    internal readonly ref struct StepState(Operation operation, InferenceContext context, CancellationToken token,
        ref InferenceStep<PlamoTranslationResult> result)
    {
        internal readonly Operation Operation = operation;
        internal readonly InferenceContext Context = context;
        internal readonly CancellationToken Token = token;
        internal readonly ref InferenceStep<PlamoTranslationResult> Result = ref result;
    }
    internal readonly ref struct ForwardState(PlamoConstants constants, StepState step)
    {
        internal readonly PlamoConstants Constants = constants;
        internal readonly StepState Step = step;
    }
}
internal enum PlamoCheckpoint { BeforePrefill, Layer, AfterForward, BeforePublish, Disposed }
internal interface IPlamoTrace
{
    bool CaptureValues => false;
    void Values(string name, ReadOnlySpan<float> values) { }
    void Tokens(ReadOnlySpan<int> ids) { }
    void CachedInputs(ReadOnlySpan<int> ids) { }
    void Step(InferenceTaskId taskId, string stage, int cacheCount) { }
    void Checkpoint(PlamoCheckpoint checkpoint, int index) { }
}

