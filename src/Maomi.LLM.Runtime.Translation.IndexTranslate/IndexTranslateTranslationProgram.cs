using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateProfile;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Core task program with explicit causal prefill, incremental decoder and publication fragments.</summary>
/// <remarks>Use the family factory. Manual composition requires token-major Float32 self KV with exactly
/// six layers, two KV heads, width 256 and capacity at least 512+MaxNewTokens-1. The cache layout cannot
/// be introspected here. Each independent request must begin with an empty sequence; reset only idle sessions.
/// Prefill is one cooperative fragment; thereafter every complete decoder input yields. Kernels check cancellation
/// within bounded loops; the runtime does not preempt a running fragment.</remarks>
public sealed partial class IndexTranslateTranslationProgram : InferenceProgram<IndexTranslateTranslationRequest, IndexTranslateTranslationResult>
{
    private readonly IndexTranslateProfile _profile;
    private readonly IndexTranslateWeights _weights;
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler _scheduler;
    private readonly int _projectionThreads;
    private readonly int _stateRetention;
    private readonly int _maxTokens;
    private readonly IIndexTranslateTrace? _trace;
    public IndexTranslateTranslationProgram(LoadedModel model, IndexTranslateTranslationSessionOptions? options = null)
        : this(model, options ?? new(), null) { }
    internal IndexTranslateTranslationProgram(LoadedModel model, IndexTranslateTranslationSessionOptions options, IIndexTranslateTrace? trace)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (options.MaxNewTokens is < 1 or > MaximumNewTokens)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be 1..160, including EOS.");
        _profile = model.Descriptor.ValidatedProfile as IndexTranslateProfile ??
            throw new EngineException(EngineError.UnsupportedProfile, "IndexTranslate requires its validated model profile.", "profile");
        _modelId = model.InstanceId; _weights = new(_profile); _kernels = model.Kernels;
        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxProjectionThreads, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(options.RetainedKvBlocks);
        RetainedKvBlocks = options.RetainedKvBlocks;
        _scheduler = model.CpuScheduler;
        if (options.MaxRetainedLinearStates is < 1 or > IndexTranslateStatePool.Capacity)
            throw new ArgumentOutOfRangeException(nameof(options.MaxRetainedLinearStates));
        _stateRetention = options.ReuseLinearState ? options.MaxRetainedLinearStates : 0;
        _projectionThreads = _kernels.UsesFma && _kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_scheduler.MaxConcurrency, options.MaxProjectionThreads) : 1;
        _maxTokens = options.MaxNewTokens; _trace = trace;
    }
    public override int WorkspaceBytes => IndexTranslateBuffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    // Production: 20,643,840 raw linear-state bytes plus array headers, bounded 65536-byte
    // source codec work, prompt/history <=672, decoded output overlap and operation metadata.
    // Diagnostic full-prefix recomputation temporarily owns a second fresh linear state.
    public override long OperationStateBytes => (_trace?.CaptureValues == true ? 96L : 64L) * 1024 * 1024;
    internal int CacheCapacity => MaximumPromptTokens + _maxTokens - 1;
    internal int RetainedKvBlocks { get; }
    public override long GetInputBytes(IndexTranslateTranslationRequest input)
    {
        ArgumentNullException.ThrowIfNull(input); ArgumentNullException.ThrowIfNull(input.Source);
        ArgumentNullException.ThrowIfNull(input.TargetLanguage);
        if (input.Source.Length > MaximumRawBytes || input.TargetLanguage.Length > 32 || input.SourceLanguage?.Length > 32)
            throw new ArgumentException("IndexTranslate input exceeds bounded raw/language length.", nameof(input));
        long bytes = 40 + StringBytes(input.Source);
        if (input.SourceLanguage is not null && !ReferenceEquals(input.Source, input.SourceLanguage)) bytes += StringBytes(input.SourceLanguage);
        if (!ReferenceEquals(input.Source, input.TargetLanguage) && !ReferenceEquals(input.SourceLanguage, input.TargetLanguage))
            bytes += StringBytes(input.TargetLanguage);
        return bytes;
        static long StringBytes(string value) => (22L + 2L * value.Length + 7) & ~7L;
    }
    public override InferenceOperation<IndexTranslateTranslationResult> CreateOperation(IndexTranslateTranslationRequest input) =>
        new Operation(this, input ?? throw new ArgumentNullException(nameof(input)));

    private ParallelAttention? CreateAttention() => _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, _kernels, IndexTranslateModel.AttendRows) : null;
    private QuantizedMatrices? CreateQuantProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 ? null :
        new(_scheduler, _projectionThreads, _kernels, _profile.EncodingKind, _profile.Tensors);

    private Bf16ParallelProjection? CreateProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 && _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, segmented: true, minimumMacs: 2048 * 512) : null;

    private enum Stage { Prefill, Decoder, Publish, Disposed }
    internal sealed class Operation(IndexTranslateTranslationProgram program, IndexTranslateTranslationRequest request)
        : InferenceOperation<IndexTranslateTranslationResult>
    {
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();
        private readonly IndexTranslateParallelHeads? _heads = program._projectionThreads > 1
            ? new(program._scheduler, program._projectionThreads, program._kernels) : null;
        private IndexTranslateTranslationRequest? _request = request;
        private readonly List<int> _history = new(MaximumPromptTokens + program._maxTokens);
        private int _sourceCount, _inputCount;
        private bool _limit;
        private Stage _stage;
        private IndexTranslateLinearState? _linear;
        public override InferenceStep<IndexTranslateTranslationResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_stage == Stage.Disposed, this);
            if (context.ModelInstanceId != program._modelId || !ReferenceEquals(context.Profile, program._profile) || !context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "IndexTranslate requires the bound model and family self KV session.", "inference");
            if (_stage == Stage.Prefill && context.Cache.ValidTokenCount != 0)
                throw new InvalidOperationException("Reset the idle IndexTranslate session before an independent translation.");
            InferenceStep<IndexTranslateTranslationResult> result = default;
            var state = new StepState(this, context, cancellationToken, ref result);
            context.WithConstants(static (IndexTranslateConstants constants, StepState step) =>
            {
                if (step.Operation._stage == Stage.Publish) step.Result = step.Operation.Publish(constants, step);
                else step.Context.WithWorkspace(0, IndexTranslateBuffers.Bytes, static (arena, state) =>
                    state.Step.Result = state.Step.Operation.Forward(new(arena), state.Constants, state.Step), new ForwardState(constants, step));
            }, state);
            return result;
        }

        private InferenceStep<IndexTranslateTranslationResult> Forward(IndexTranslateBuffers buffers, IndexTranslateConstants constants, StepState step)
        {
            var ct = step.Token;
            // Only after CPU admission. The diagnostic full-prefix state stays independent.
            _linear ??= new(program._stateRetention > 0 ? constants.StatePool : null, program._stateRetention);
            var model = new IndexTranslateModel(step.Context, program._kernels, program._weights, constants, buffers, _linear, program._trace, ct, _parallel, _heads, _attention, _quant);
            Stage completedStage = _stage;
            if (_stage == Stage.Prefill)
            {
                Checkpoint(IndexTranslateCheckpoint.BeforePrefill, 0, ct);
                var request = _request!;
                var encoded = constants.Tokenizer.Prepare(request.Source, request.SourceLanguage, request.TargetLanguage, program._maxTokens, ct);
                _request = null; _sourceCount = encoded.SourceIds.Length; _inputCount = encoded.PromptIds.Length;
                _history.AddRange(encoded.PromptIds);
                program._trace?.Tokens(encoded.PromptIds);
                // Do not retain the rendered prompt or source IDs across the fragment.
                if (program._trace?.IncrementalPrefill == true)
                {
                    for (int i = 0; i < encoded.PromptIds.Length; i++)
                        model.Forward(encoded.PromptIds.AsSpan(i, 1), i, tracePrefix: i == encoded.PromptIds.Length - 1 ? "incremental" : null);
                }
                else model.Forward(encoded.PromptIds, 0, tracePrefix: "prefill");
                _stage = Stage.Decoder;
            }
            else
            {
                Span<int> input = stackalloc int[1] { _history[^1] };
                int generatedCount = _history.Count - _inputCount;
                model.Forward(input, step.Context.Cache.ValidTokenCount, tracePrefix: generatedCount == 1 && program._trace?.IncrementalPrefill != true ? "decode" : null);
                if (generatedCount == 1 && program._trace?.CaptureValues == true && program._trace.IncrementalPrefill != true)
                {
                    // Diagnostic recomputation uses declared scratch and never mutates Core KV.
                    // Capture cached logits before that scratch is overwritten.
                    program._trace.Values("diagnostic.cached.logits", buffers.Logits);
                    buffers.Logits.CopyTo(buffers.SavedLogits);
                    using var fresh = new IndexTranslateLinearState();
                    var diagnostic = new IndexTranslateModel(step.Context, program._kernels, program._weights, constants, buffers, fresh, program._trace, ct, _parallel, _heads, _attention, _quant);
                    diagnostic.Forward(CollectionsMarshal.AsSpan(_history), 0, writeCache: false, tracePrefix: "fullprefix");
                    program._trace.Values("diagnostic.fullprefix.logits", buffers.Logits);
                    buffers.SavedLogits.CopyTo(buffers.Logits);
                }
            }
            int next = Select(buffers.Logits, ct);
            if (_history.Count - _inputCount == program._maxTokens - 1) { _limit = true; next = 248044; }
            _history.Add(next);
            Checkpoint(IndexTranslateCheckpoint.AfterForward, _history.Count - _inputCount, ct);
            program._trace?.Step(step.Context.TaskId, completedStage.ToString(), step.Context.Cache.ValidTokenCount);
            ct.ThrowIfCancellationRequested();
            if (next is 248044 or 248046) _stage = Stage.Publish;
            return InferenceStep<IndexTranslateTranslationResult>.Yield(next.ToString(CultureInfo.InvariantCulture));
        }
        private InferenceStep<IndexTranslateTranslationResult> Publish(IndexTranslateConstants constants, StepState step)
        {
            if (program._trace is { } trace)
            {
                Span<int> ids = stackalloc int[step.Context.Cache.ValidTokenCount];
                step.Context.Cache.ReadTokenIds(0, ids); trace.CachedInputs(ids);
            }
            step.Token.ThrowIfCancellationRequested();
            var text = constants.Tokenizer.Cleanup(constants.Tokenizer.Decode(CollectionsMarshal.AsSpan(_history)[_inputCount..], true, step.Token), step.Token);
            step.Token.ThrowIfCancellationRequested();
            var output = new IndexTranslateTranslationResult(text, _history, _sourceCount, _inputCount, _limit, step.Context.Cache.ValidTokenCount);
            Checkpoint(IndexTranslateCheckpoint.BeforePublish, output.GeneratedTokenCount, step.Token);
            return InferenceStep<IndexTranslateTranslationResult>.Complete(output);
        }
        private void Checkpoint(IndexTranslateCheckpoint checkpoint, int index, CancellationToken ct)
        { program._trace?.Checkpoint(checkpoint, index); ct.ThrowIfCancellationRequested(); }
        public override void Dispose()
        {
            if (_stage == Stage.Disposed) return;
            _stage = Stage.Disposed; _request = null; _history.Clear();
            var linear = _linear; _linear = null; linear?.Dispose(program._trace);
            program._trace?.Checkpoint(IndexTranslateCheckpoint.Disposed, 0);
        }
    }
    internal static int Select(ReadOnlySpan<float> logits, CancellationToken ct)
    {
        int best = 0; float maximum = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(logits[i])) throw new ArithmeticException("Nonfinite IndexTranslate logit.");
            if (logits[i] > maximum) { maximum = logits[i]; best = i; }
        }
        return best;
    }
    internal readonly ref struct StepState(Operation operation, InferenceContext context, CancellationToken token,
        ref InferenceStep<IndexTranslateTranslationResult> result)
    {
        internal readonly Operation Operation = operation;
        internal readonly InferenceContext Context = context;
        internal readonly CancellationToken Token = token;
        internal readonly ref InferenceStep<IndexTranslateTranslationResult> Result = ref result;
    }
    internal readonly ref struct ForwardState(IndexTranslateConstants constants, StepState step)
    {
        internal readonly IndexTranslateConstants Constants = constants;
        internal readonly StepState Step = step;
    }
}
internal enum IndexTranslateCheckpoint { BeforePrefill, Layer, AfterForward, BeforePublish, Disposed }
internal interface IIndexTranslateTrace
{
    // Test diagnostics borrow complete actual state; no allocation or retained storage in production.
    void ForwardState(int past, int rows, int sourceLayer, string kind, ReadOnlySpan<float> values, bool tokenMajor) { }
    void ForwardOutput(int past, int layer, string kind, ReadOnlySpan<float> values) { }
    bool CaptureValues => false;
    bool IncrementalPrefill => false;
    void Values(string name, ReadOnlySpan<float> values) { }
    void HeadValues(string name, ReadOnlySpan<float> tokenMajor, int rows, int heads, int width) { }
    void TokenValues(string name, ReadOnlySpan<int> ids) { }
    void PositionValues(string name, ReadOnlySpan<long> positions, int past, int rows) { }
    void LinearStateCleared(ReadOnlySpan<float> recurrent, ReadOnlySpan<float> convolution) { }
    void Tokens(ReadOnlySpan<int> ids) { }
    void CachedInputs(ReadOnlySpan<int> ids) { }
    void Step(InferenceTaskId taskId, string stage, int cacheCount) { }
    void Checkpoint(IndexTranslateCheckpoint checkpoint, int index) { }
}
