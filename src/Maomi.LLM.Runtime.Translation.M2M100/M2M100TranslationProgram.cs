using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

/// <summary>Independent translations on Core's encoder, incremental decoder and publication steps.</summary>
/// <remarks>Use the family session factory to configure the transaction. When manually composing a Core session,
/// supply token-major Float32 KV with 12 decoder layers for M2M100-418M or 3 for SMALL-100, 16 heads,
/// head width 64 and capacity 160 tokens. Begin each independent request with an empty sequence.
/// Call ResetSession on the idle Core session before reusing it. The program cannot inspect the supplied layout.</remarks>
public sealed class M2M100TranslationProgram : InferenceProgram<M2M100TranslationRequest, M2M100TranslationResult>
{
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly M2M100Profile _profile;
    private readonly M2M100Weights _weights;
    private readonly CpuScheduler _scheduler;
    private readonly int _projectionThreads;
    private readonly int _maxTokens;
    private readonly IM2M100Trace? _trace;

    public M2M100TranslationProgram(LoadedModel model, M2M100TranslationSessionOptions? options = null)
        : this(model, options ?? new(), null) { }

    internal M2M100TranslationProgram(LoadedModel model, M2M100TranslationSessionOptions options, IM2M100Trace? trace)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentOutOfRangeException.ThrowIfNegative(options.RetainedKvBlocks);
        RetainedKvBlocks = options.RetainedKvBlocks;
        if (options.MaxNewTokens is < 1 or > MaximumNewTokens)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxNewTokens must be 1..160.");
        _profile = model.Descriptor.ValidatedProfile as M2M100Profile ??
            throw new EngineException(EngineError.UnsupportedProfile, "M2M100 requires a validated family export.", "profile");
        _weights = new(_profile);
        _modelId = model.InstanceId;
        _kernels = model.Kernels;
        ArgumentOutOfRangeException.ThrowIfLessThan(options.MaxProjectionThreads, 1);
        _scheduler = model.CpuScheduler;
        _projectionThreads = _kernels.Mode == CpuKernelMode.Avx2
            ? Math.Min(_scheduler.MaxConcurrency, options.MaxProjectionThreads) : 1;
        _maxTokens = options.MaxNewTokens;
        _trace = trace;
    }

    internal int DecoderLayers => _profile.DecoderLayers;
    internal int RetainedKvBlocks { get; }
    public override int WorkspaceBytes => M2M100Buffers.Bytes;
    public override bool ReuseWorkspaceAcrossYields => true;
    public override long OperationStateBytes => 32L * 1024 * 1024 + DecoderLayers * 2L * MaximumSourceTokens * HiddenSize * sizeof(float)
        + (_profile.BatchVocabulary ? HiddenSize * sizeof(float) + 512 : 0)
        + (CanBatchDecoder ? DecoderBatch.RequestBytes(DecoderLayers) : 0);

    private bool CanBatchDecoder => _profile.BatchVocabulary && _projectionThreads == 1 && _trace is null;

    public override long GetInputBytes(M2M100TranslationRequest input)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(input.Source);
        ArgumentNullException.ThrowIfNull(input.SourceLanguage);
        ArgumentNullException.ThrowIfNull(input.TargetLanguage);
        // 64-bit aligned sizes of the record and its distinct retained UTF-16 strings.
        long bytes = 40 + StringBytes(input.Source);
        if (!ReferenceEquals(input.Source, input.SourceLanguage)) bytes += StringBytes(input.SourceLanguage);
        if (!ReferenceEquals(input.Source, input.TargetLanguage) && !ReferenceEquals(input.SourceLanguage, input.TargetLanguage))
            bytes += StringBytes(input.TargetLanguage);
        return bytes;

        static long StringBytes(string text) => (22L + 2L * text.Length + 7L) & ~7L;
    }

    public override InferenceOperation<M2M100TranslationResult> CreateOperation(M2M100TranslationRequest input) =>
        new Operation(this, input ?? throw new ArgumentNullException(nameof(input)));

    private enum Stage { Encoder, Decoder, Publish, Disposed }

    internal sealed class Operation(M2M100TranslationProgram program, M2M100TranslationRequest request)
        : InferenceOperation<M2M100TranslationResult>
    {
        private readonly Float32ParallelProjection? _parallel = program._projectionThreads > 1
            // Each 1024 x 1024 attention matrix streams 4 MiB even for a single token.
            ? new(program._scheduler, program._projectionThreads, program._kernels, minimumMacs: 1024 * 1024) : null;
        private readonly CompactDecoderProjection? _packed = program._profile.PackDecoder
            ? new(program._scheduler, program._projectionThreads) : null;
        private M2M100TranslationRequest? _request = request;
        private readonly List<int> _generated = new(program._maxTokens + 1) { DecoderStartId };
        private TranslationKvBuffer? _cross;
        private int _sourceCount, _targetId;
        private Stage _stage;
        private bool _limit;
        private VocabularyBatch.Request? _vocabulary;
        private bool _pending;
        private DecoderBatch.Row? _row;

        public override InferenceStep<M2M100TranslationResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObjectDisposedException.ThrowIf(_stage == Stage.Disposed, this);
            if (context.ModelInstanceId != program._modelId || !ReferenceEquals(context.Profile, program._profile) || !context.HasCache)
                throw new EngineException(EngineError.UnsupportedProfile, "Translation requires its bound model and a family self KV session.", "inference");
            if (_stage == Stage.Encoder && context.Cache.ValidTokenCount != 0)
                throw new InvalidOperationException("Reset the idle translation session before submitting an independent source.");

            InferenceStep<M2M100TranslationResult> result = default;
            var args = new StepArgs(this, context, cancellationToken, ref result);
            context.WithConstants(static (M2M100Constants constants, StepArgs step) =>
            {
                if (step.Operation._stage == Stage.Publish)
                    step.Result = step.Operation.Publish(constants, step);
                else
                    step.Context.WithWorkspace(0, M2M100Buffers.Bytes, static (arena, s) =>
                        s.Step.Result = s.Step.Operation.Forward(arena, s.Constants, s.Step), new ForwardArgs(constants, step));
            }, args);
            return result;
        }

        private InferenceStep<M2M100TranslationResult> Forward(Span<byte> arena, M2M100Constants constants, StepArgs step)
        {
            var ct = step.Token;
            if (_stage == Stage.Encoder)
            {
                Checkpoint(M2M100Checkpoint.BeforeEncoder, 0, ct);
                var input = _request!;
                var tokenizer = constants.Tokenizer;
                var source = tokenizer.Encode(input.Source, input.SourceLanguage, input.TargetLanguage, ct);
                _targetId = tokenizer.GetLanguageId(input.TargetLanguage);
                _request = null;
                program._trace?.Tokens(source);
                ct.ThrowIfCancellationRequested();
                _sourceCount = source.Length;
                _cross = new(checked(program.DecoderLayers * 2 * _sourceCount * HiddenSize));
                var encoder = new M2M100Model(step.Context, program._kernels, program._weights, constants,
                    new(arena, _cross.Span, _sourceCount), _cross, _sourceCount, program._trace, ct, _parallel, _packed);
                encoder.Encode(source);
                Checkpoint(M2M100Checkpoint.AfterEncoder, 0, ct);
                _stage = Stage.Decoder;
                return InferenceStep<M2M100TranslationResult>.Yield();
            }

            int position = _generated.Count - 1;
            var decoder = new M2M100Model(step.Context, program._kernels, program._weights, constants, new(arena),
                _cross!, _sourceCount, program._trace, ct, _parallel, _packed);
            _limit = position == program._maxTokens - 1;
            int? forced = _limit ? EndId :
                position == 0 && program._profile.ForceDecoderLanguage ? _targetId : null;
            if (program._trace is null && !_limit)
                _vocabulary ??= constants.Vocabulary?.Open(program._scheduler, program._projectionThreads);
            int next;
            if (_pending)
                next = decoder.CompleteVocabulary(_vocabulary!);
            else if (program.CanBatchDecoder && !_limit && _vocabulary is not null &&
                (_vocabulary.Owner.HasBacklog(program._scheduler.MaxConcurrency) || _row is { Status: not DecoderBatch.Stage.New }))
            {
                _row ??= new(constants.Decoder!, _cross!, _sourceCount, program.DecoderLayers);
                next = decoder.DecodeBatch(_row, _generated[^1], position, forced, _vocabulary);
            }
            else
                next = decoder.Decode(_generated[^1], position, forced, _vocabulary);
            if (next == DecoderBatch.Pending) return InferenceStep<M2M100TranslationResult>.Yield();
            _pending = next == VocabularyBatch.Pending;
            if (_pending) return InferenceStep<M2M100TranslationResult>.Yield();
            if (position == 1 && program._trace?.CaptureValues == true)
                decoder.TraceFullSecondStep(_generated[1]);
            _generated.Add(next);
            Checkpoint(M2M100Checkpoint.AfterDecoder, position + 1, ct);
            if (next == EndId) _stage = Stage.Publish;
            return InferenceStep<M2M100TranslationResult>.Yield(next.ToString(CultureInfo.InvariantCulture));
        }

        private InferenceStep<M2M100TranslationResult> Publish(M2M100Constants constants, StepArgs step)
        {
            if (program._trace is { } trace)
            {
                Span<int> cached = stackalloc int[step.Context.Cache.ValidTokenCount];
                step.Context.Cache.ReadTokenIds(0, cached);
                trace.CachedInputs(cached);
                step.Token.ThrowIfCancellationRequested();
            }
            var text = constants.Tokenizer.Decode(CollectionsMarshal.AsSpan(_generated), step.Token);
            var output = new M2M100TranslationResult(text, _generated, _sourceCount, _limit);
            Checkpoint(M2M100Checkpoint.BeforePublish, output.GeneratedTokenCount, step.Token);
            return InferenceStep<M2M100TranslationResult>.Complete(output);
        }

        private void Checkpoint(M2M100Checkpoint checkpoint, int index, CancellationToken ct)
        {
            program._trace?.Checkpoint(checkpoint, index);
            ct.ThrowIfCancellationRequested();
        }

        public override void Dispose()
        {
            if (_stage == Stage.Disposed) return;
            _stage = Stage.Disposed;
            _row?.Dispose();
            _vocabulary?.Dispose();
            _request = null;
            _cross?.Dispose();
            _cross = null;
            _generated.Clear();
            program._trace?.Checkpoint(M2M100Checkpoint.Disposed, 0);
        }
    }

    internal readonly ref struct StepArgs(Operation operation, InferenceContext context, CancellationToken ct,
        ref InferenceStep<M2M100TranslationResult> result)
    {
        internal readonly Operation Operation = operation;
        internal readonly InferenceContext Context = context;
        internal readonly CancellationToken Token = ct;
        internal readonly ref InferenceStep<M2M100TranslationResult> Result = ref result;
    }

    internal readonly ref struct ForwardArgs(M2M100Constants constants, StepArgs step)
    {
        internal readonly M2M100Constants Constants = constants;
        internal readonly StepArgs Step = step;
    }
}

internal enum M2M100Checkpoint { BeforeEncoder, EncoderLayer, AfterEncoder, DecoderLayer, AfterDecoder, BeforePublish, Disposed }

internal interface IM2M100Trace
{
    bool CaptureValues => false;
    void Tokens(ReadOnlySpan<int> ids) { }
    void Values(string name, ReadOnlySpan<float> values) { }
    void CachedInputs(ReadOnlySpan<int> ids) { }
    void Checkpoint(M2M100Checkpoint checkpoint, int index) { }
}
