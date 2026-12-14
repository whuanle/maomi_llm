using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

/// <summary>Explicit registration and bounded CPU document recognition for the pinned OXR-1.0 checkpoint.</summary>
public static class OxrRuntime
{
    public const string Profile = "maomi.oxr1.document.bf16-f32.v1";
    public const string ModelSha256 = "795bb2f1faac579f58829913f2c606202531a96c1203e19ef7a70b103fb7ea51";
    public static ModelAdapter Adapter { get; } = new OxrAdapter();
    /// <summary>Loads a reusable document reader with a private runtime for independent pages.</summary>
    public static OxrReader Load(string path, CancellationToken cancellationToken = default)
        => new(path, cancellationToken);

    public static int WorkspaceBytes(OxrSessionOptions? options = null)
    {
        options ??= new(); options.Validate();
        // Vision peak includes caller prompt/fused buffers, restored activations and
        // 65536-way soft probabilities (~78,113 bytes/patch). Prefill rows are at
        // most patches/4+22; incremental attention/cache reads need <9KB/context token.
        // The fixed allowance covers weight tiles, position table, row scratch and alignment.
        return checked(16 * 1024 * 1024 + options.MaxPatches * 80000 + options.MaxContextTokens * 9000);
    }
    public static long OperationStateBytes(OxrSessionOptions? options = null)
    { options ??= new(); options.Validate(); return options.OperationBytes; }
    public static InferenceSession<OxrRequest, OxrDocumentResult> CreateOxrSession(this InferenceRuntime runtime,
        LoadedModel model, OxrSessionOptions? options = null, string? conversationId = null, OxrObserver? observer = null)
    {
        ArgumentNullException.ThrowIfNull(runtime); ArgumentNullException.ThrowIfNull(model);
        options ??= new(); options.Validate();
        if (model.Descriptor.ValidatedProfile is not OxrProfile)
            throw new EngineException(EngineError.UnsupportedProfile, "Expected the pinned OXR profile.", "profile");
        return runtime.CreateSession(model, Adapter, new OxrProgram(model.Kernels, model.CpuScheduler, options, observer), new()
        {
            ConversationId = conversationId,
            KvCacheLayout = new KvCacheLayout(28, 8, 128, options.MaxContextTokens, KvCacheElementType.Float32)
        });
    }
}

internal sealed class OxrProgram(CpuKernelDispatch kernels, CpuScheduler scheduler, OxrSessionOptions options, OxrObserver? observer)
    : InferenceProgram<OxrRequest, OxrDocumentResult>
{
    public override int WorkspaceBytes => OxrRuntime.WorkspaceBytes(options);
    public override long OperationStateBytes => options.OperationBytes;
    public override long GetInputBytes(OxrRequest input)
    {
        ArgumentNullException.ThrowIfNull(input);
        var shape = OxrImageProcessing.ResizeShape(input.Height, input.Width, input.MinPixels, input.MaxPixels);
        int atoms = checked(shape.Height * shape.Width / 1024);
        int fixedTokens = input.Task switch { OxrTask.Text => 18, OxrTask.WholePage => 20, OxrTask.Table => 21, _ => 22 };
        if (checked(shape.Height * shape.Width) > options.MaxImagePixels || input.MaxNewTokens > options.MaxGeneratedTokens ||
            checked(atoms + fixedTokens + input.MaxNewTokens) > options.MaxContextTokens)
            throw new EngineException(EngineError.InputLimitExceeded, "OXR request exceeds this session's image/context/generation bounds.", "input");
        return input.RetainedBytes;
    }
    public override InferenceOperation<OxrDocumentResult> CreateOperation(OxrRequest input) => new Operation(input, new OxrProjection(kernels, scheduler), options, observer, WorkspaceBytes);

    internal sealed class Operation(OxrRequest input, OxrProjection kernels, OxrSessionOptions options, OxrObserver? observer, int workspaceBytes)
        : InferenceOperation<OxrDocumentResult>
    {
        private readonly int[] _generated = new int[input.MaxNewTokens];
        private readonly float[] _logits = new float[151936];
        private int _count, _promptTokens, _computed, _height, _width;
        private OxrDocumentResult? _result;
        public override InferenceStep<OxrDocumentResult> ExecuteStep(InferenceContext context, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            if (context.Profile is not OxrProfile || !context.HasCache) throw new InvalidOperationException("OXR requires its validated profile and Core KV layout.");
            if (_count == 0 && context.Cache.BaseTokenCount != 0)
                throw new EngineException(EngineError.ContextRequired, "ResetSession is required for each independent OXR image.", "session");
            context.WithConstants(static (OxrConstants constants, RunState run) =>
                run.Context.WithWorkspace(0, run.Operation.WorkspaceBytes, static (bytes, state) =>
                {
                    var arena = new OxrArena(bytes); state.Run.Operation.Step(state.Run.Context, state.Constants, ref arena, state.Run.Ct);
                }, new ConstantState(constants, run)), new RunState(this, context, ct));
            ct.ThrowIfCancellationRequested();
            return _result is { } result ? InferenceStep<OxrDocumentResult>.Complete(result) : InferenceStep<OxrDocumentResult>.Yield();
        }
        private int WorkspaceBytes => workspaceBytes;
        private void Step(InferenceContext context, OxrConstants constants, ref OxrArena arena, CancellationToken ct)
        {
            if (_count == 0)
            {
                (_height, _width) = OxrImageProcessing.ResizeShape(input.Height, input.Width, input.MinPixels, input.MaxPixels);
                int atoms = checked(_height * _width / 1024); _promptTokens = constants.PromptLength(input.Task, atoms);
                if (_promptTokens + input.MaxNewTokens > options.MaxContextTokens) throw new InvalidOperationException("Frozen prompt/context accounting drift.");
                Span<int> ids = arena.Ints(_promptTokens); constants.Prompt(input.Task, atoms, ids); observer?.InputTokenIds(ids); ct.ThrowIfCancellationRequested();
                Span<float> embeddings = arena.Floats(checked(_promptTokens * 1024));
                Span<float> fused = arena.Floats(checked(atoms * 1024)); int mark = arena.Mark;
                _ = OxrNetwork.Vision(context, kernels, constants, input, fused, observer, ref arena, ct);
                arena.Reset(mark); int atom = 0;
                for (int i = 0; i < ids.Length; i++)
                {
                    ct.ThrowIfCancellationRequested(); var row = embeddings.Slice(i * 1024, 1024);
                    if (ids[i] == -300) fused.Slice(atom++ * 1024, 1024).CopyTo(row);
                    else if (ids[i] < 0) OxrMath.Embedding(context, constants, "vte.weight", ids[i] == -301 ? 65532 : 65533, row);
                    else OxrMath.Embedding(context, constants, "llm.model.embed_tokens.weight", ids[i], row);
                }
                observer?.MultimodalEmbeddings(embeddings); ct.ThrowIfCancellationRequested();
                OxrNetwork.Text(context, kernels, constants, embeddings, ids, 0, _logits, 0, observer, ref arena, ct);
                _computed = _promptTokens;
            }
            else
            {
                Span<int> ids = arena.Ints(1); ids[0] = _generated[_count - 1]; Span<float> embedding = arena.Floats(1024);
                OxrMath.Embedding(context, constants, "llm.model.embed_tokens.weight", ids[0], embedding);
                OxrNetwork.Text(context, kernels, constants, embedding, ids, _computed, _logits, _count, observer, ref arena, ct); _computed++;
            }
            ct.ThrowIfCancellationRequested(); int selected = 0;
            for (int i = 0; i < _logits.Length; i++)
            { if (!float.IsFinite(_logits[i])) throw new InvalidDataException("Non-finite OXR generation logits."); if (_logits[i] > _logits[selected]) selected = i; }
            _generated[_count++] = selected; bool eos = selected is 151643 or 151645;
            if (eos || _count == input.MaxNewTokens)
            {
                string text = constants.Decode(_generated.AsSpan(0, _count)); observer?.BeforePublish(); ct.ThrowIfCancellationRequested();
                _result = new(text, _generated.AsSpan(0, _count).ToArray(), input.Task,
                    eos ? OxrTerminationReason.EndOfSequence : OxrTerminationReason.TokenLimit, _promptTokens, _computed, _width, _height);
            }
        }
        public override void Dispose() { Array.Clear(_generated); Array.Clear(_logits); _result = null; }
    }
    internal readonly ref struct RunState(Operation operation, InferenceContext context, CancellationToken ct)
    { internal readonly Operation Operation = operation; internal readonly InferenceContext Context = context; internal readonly CancellationToken Ct = ct; }
    internal readonly ref struct ConstantState(OxrConstants constants, RunState run)
    { internal readonly OxrConstants Constants = constants; internal readonly RunState Run = run; }
}
