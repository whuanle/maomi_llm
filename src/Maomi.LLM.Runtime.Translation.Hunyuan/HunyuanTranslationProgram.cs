using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>Core task program with explicit causal prefill, incremental decoder and publication fragments.</summary>
/// <remarks>Use the family factory. Manual composition requires token-major Float32 self KV with exactly
/// 32 layers, four KV heads, width 128 and capacity at least 512+MaxNewTokens-1. The cache layout cannot
/// be introspected here. Each independent request must begin with an empty sequence; reset only idle sessions.
/// Prefill is one cooperative fragment; thereafter every complete decoder input yields. Kernels check cancellation
/// within bounded loops; the runtime does not preempt a running fragment.</remarks>
public sealed partial class HunyuanTranslationProgram : InferenceProgram<HunyuanTranslationRequest, HunyuanTranslationResult>
{
    private readonly HunyuanProfile _profile;
    private readonly HunyuanWeights _weights;
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler _scheduler;
    private readonly int _projectionThreads;
    private readonly int _maxTokens;
    private readonly IHunyuanTrace? _trace;
    public HunyuanTranslationProgram(LoadedModel model, HunyuanTranslationSessionOptions? options = null)
        : this(model, options ?? new(), null) { }
    internal HunyuanTranslationProgram(LoadedModel model, HunyuanTranslationSessionOptions options, IHunyuanTrace? trace)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (options.MaxNewTokens is < 1 or > MaximumNewTokens)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be 1..160, including EOS.");
        _profile = model.Descriptor.ValidatedProfile as HunyuanProfile ??
            throw new EngineException(EngineError.UnsupportedProfile, "Hunyuan requires its validated model profile.", "profile");
        _modelId = model.InstanceId; _weights = new(_profile); _kernels = model.Kernels;
        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxProjectionThreads, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(options.RetainedKvBlocks);
        RetainedKvBlocks = options.RetainedKvBlocks;
        _scheduler = model.CpuScheduler;
        _projectionThreads = _kernels.UsesFma && _kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_scheduler.MaxConcurrency, options.MaxProjectionThreads) : 1;
        _maxTokens = options.MaxNewTokens; _trace = trace;
    }
    public override int WorkspaceBytes => HunyuanBuffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    // Conservative managed peak: bounded raw/formatted strings, tokenizer segments, Unicode/rank-BPE
    // temporaries, source/prompt ID arrays, history <=672, decode/output construction overlap and operation.
    // No activations or KV arrays are retained outside Core workspace/cache.
    public override long OperationStateBytes => 32L * 1024 * 1024;
    internal int CacheCapacity => MaximumPromptTokens + _maxTokens - 1;
    internal int RetainedKvBlocks { get; }
    public override long GetInputBytes(HunyuanTranslationRequest input)
    {
        ArgumentNullException.ThrowIfNull(input); ArgumentNullException.ThrowIfNull(input.Source);
        ArgumentNullException.ThrowIfNull(input.SourceLanguage); ArgumentNullException.ThrowIfNull(input.TargetLanguage);
        long bytes = 40 + StringBytes(input.Source);
        if (!ReferenceEquals(input.Source, input.SourceLanguage)) bytes += StringBytes(input.SourceLanguage);
        if (!ReferenceEquals(input.Source, input.TargetLanguage) && !ReferenceEquals(input.SourceLanguage, input.TargetLanguage))
            bytes += StringBytes(input.TargetLanguage);
        return bytes;
        static long StringBytes(string value) => (22L + 2L * value.Length + 7) & ~7L;
    }
    public override InferenceOperation<HunyuanTranslationResult> CreateOperation(HunyuanTranslationRequest input) =>
        new Operation(this, input ?? throw new ArgumentNullException(nameof(input)));

    // Dispatchers hold pinned addresses only during a synchronous projection or
    // attention call. Each operation owns its own pair, even on a shared program.
    private ParallelAttention? CreateAttention() => _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, _kernels, HunyuanModel.AttendRows) : null;

    // Include the 2048 x 512 single-token K and V projections.
    private Bf16ParallelProjection? CreateProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 && _projectionThreads > 1
        ? new(_scheduler, _projectionThreads, segmented: false, minimumMacs: HiddenSize * KvHeads * HeadWidth) : null;

    private QuantizedMatrices? CreateQuantProjection() => _profile.EncodingKind == TranslationEncoding.Bf16 ? null :
        new(_scheduler, _projectionThreads, _kernels, _profile.EncodingKind, _profile.Tensors);

    private enum Stage { Prefill, Decoder, Publish, Disposed }
    internal sealed class Operation(HunyuanTranslationProgram program, HunyuanTranslationRequest request)
        : InferenceOperation<HunyuanTranslationResult>
    {
        private HunyuanTranslationRequest? _request = request;
        private readonly ParallelAttention? _attention = program.CreateAttention();
        private readonly Bf16ParallelProjection? _parallel = program.CreateProjection();
        private readonly QuantizedMatrices? _quant = program.CreateQuantProjection();
        private readonly List<int> _history = new(MaximumPromptTokens + program._maxTokens);
        private int _sourceCount, _inputCount;
        private bool _limit;
        private Stage _stage;
        public override InferenceStep<HunyuanTranslationResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_stage == Stage.Disposed, this);
            if (context.ModelInstanceId != program._modelId || !ReferenceEquals(context.Profile, program._profile) || !context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Hunyuan requires the bound model and family self KV session.", "inference");
            if (_stage == Stage.Prefill && context.Cache.ValidTokenCount != 0)
                throw new InvalidOperationException("Reset the idle Hunyuan session before an independent translation.");
            InferenceStep<HunyuanTranslationResult> result = default;
            var state = new StepState(this, context, cancellationToken, ref result);
            context.WithConstants(static (HunyuanConstants constants, StepState step) =>
            {
                if (step.Operation._stage == Stage.Publish) step.Result = step.Operation.Publish(constants, step);
                else step.Context.WithWorkspace(0, HunyuanBuffers.Bytes, static (arena, state) =>
                    state.Step.Result = state.Step.Operation.Forward(new(arena), state.Constants, state.Step), new ForwardState(constants, step));
            }, state);
            return result;
        }

        private InferenceStep<HunyuanTranslationResult> Forward(HunyuanBuffers buffers, HunyuanConstants constants, StepState step)
        {
            var ct = step.Token;
            var model = new HunyuanModel(step.Context, program._kernels, program._weights, constants, buffers, program._trace, ct, _parallel, _attention, _quant);
            Stage completedStage = _stage;
            if (_stage == Stage.Prefill)
            {
                Checkpoint(HunyuanCheckpoint.BeforePrefill, 0, ct);
                var request = _request!;
                var encoded = constants.Tokenizer.EncodeInput(request.Source, request.SourceLanguage, request.TargetLanguage, ct);
                _request = null; _sourceCount = encoded.SourceTokenCount; _inputCount = encoded.InputCount;
                _history.AddRange(encoded.PromptIds);
                program._trace?.Tokens(encoded.PromptIds);
                // Do not retain the rendered prompt or source IDs across the fragment.
                model.Forward(encoded.PromptIds, 0, tracePrefix: "prefill");
                _stage = Stage.Decoder;
            }
            else
            {
                Span<int> input = stackalloc int[1] { _history[^1] };
                int generatedCount = _history.Count - _inputCount;
                model.Forward(input, step.Context.Cache.ValidTokenCount, tracePrefix: generatedCount == 1 ? "decode1" : null);
            }
            // Select from cached logits before diagnostic recomputation reuses the scratch.
            bool comparePrefix = completedStage == Stage.Decoder && _history.Count - _inputCount == 1
                && program._trace?.CaptureValues == true;
            if (comparePrefix) program._trace!.Values("decode1.cached_for_parity", buffers.Logits);
            int next = Select(buffers.Logits, CollectionsMarshal.AsSpan(_history), ct);
            if (comparePrefix)
            {
                model.Forward(CollectionsMarshal.AsSpan(_history), 0, writeCache: false);
                program._trace!.Values("decode1.full_prefix_last_logits", buffers.Logits);
            }
            if (_history.Count - _inputCount == program._maxTokens - 1) { _limit = true; next = EndId; }
            _history.Add(next);
            Checkpoint(HunyuanCheckpoint.AfterForward, _history.Count - _inputCount, ct);
            program._trace?.Step(step.Context.TaskId, completedStage.ToString(), step.Context.Cache.ValidTokenCount);
            ct.ThrowIfCancellationRequested();
            if (next == EndId) _stage = Stage.Publish;
            return InferenceStep<HunyuanTranslationResult>.Yield(next.ToString(CultureInfo.InvariantCulture));
        }
        private InferenceStep<HunyuanTranslationResult> Publish(HunyuanConstants constants, StepState step)
        {
            if (program._trace is { } trace)
            {
                Span<int> ids = stackalloc int[step.Context.Cache.ValidTokenCount];
                step.Context.Cache.ReadTokenIds(0, ids); trace.CachedInputs(ids);
            }
            var text = constants.Tokenizer.Decode(CollectionsMarshal.AsSpan(_history)[_inputCount..], ct: step.Token);
            var output = new HunyuanTranslationResult(text, _history, _sourceCount, _inputCount, _limit, step.Context.Cache.ValidTokenCount);
            Checkpoint(HunyuanCheckpoint.BeforePublish, output.GeneratedTokenCount, step.Token);
            return InferenceStep<HunyuanTranslationResult>.Complete(output);
        }
        private void Checkpoint(HunyuanCheckpoint checkpoint, int index, CancellationToken ct)
        { program._trace?.Checkpoint(checkpoint, index); ct.ThrowIfCancellationRequested(); }
        public override void Dispose()
        {
            if (_stage == Stage.Disposed) return;
            _stage = Stage.Disposed; _request = null; _history.Clear();
            program._trace?.Checkpoint(HunyuanCheckpoint.Disposed, 0);
        }
    }
    internal static int Select(Span<float> logits, ReadOnlySpan<int> history, CancellationToken ct)
    {
        // A bounded vocabulary bitset avoids applying the penalty twice to repeated IDs.
        Span<uint> seen = stackalloc uint[(VocabularySize + 31) / 32]; seen.Clear();
        foreach (int id in history)
        {
            ct.ThrowIfCancellationRequested(); uint mask = 1u << (id & 31);
            if ((seen[id >> 5] & mask) != 0) continue;
            seen[id >> 5] |= mask;
            logits[id] = logits[id] < 0 ? logits[id] * 1.05f : logits[id] / 1.05f;
        }
        int best = 0; float maximum = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(logits[i])) throw new ArithmeticException("Nonfinite Hunyuan logit.");
            if (logits[i] > maximum) { maximum = logits[i]; best = i; }
        }
        return best;
    }
    internal readonly ref struct StepState(Operation operation, InferenceContext context, CancellationToken token,
        ref InferenceStep<HunyuanTranslationResult> result)
    {
        internal readonly Operation Operation = operation;
        internal readonly InferenceContext Context = context;
        internal readonly CancellationToken Token = token;
        internal readonly ref InferenceStep<HunyuanTranslationResult> Result = ref result;
    }
    internal readonly ref struct ForwardState(HunyuanConstants constants, StepState step)
    {
        internal readonly HunyuanConstants Constants = constants;
        internal readonly StepState Step = step;
    }
}
internal enum HunyuanCheckpoint { BeforePrefill, Layer, AfterForward, BeforePublish, Disposed }
internal interface IHunyuanTrace
{
    bool CaptureValues => false;
    void Values(string name, ReadOnlySpan<float> values) { }
    void Tokens(ReadOnlySpan<int> ids) { }
    void CachedInputs(ReadOnlySpan<int> ids) { }
    void Step(InferenceTaskId taskId, string stage, int cacheCount) { }
    void Checkpoint(HunyuanCheckpoint checkpoint, int index) { }
}
