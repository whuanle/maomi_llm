using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// A single pinned GGUF module may supply its own FP32 packer at load time.
// Keep this off the public definition record so copying pins cannot transfer a packer.
internal interface IFp32RecognitionPlan
{
    void Validate(GgufDocument document);
    ChannelsLastPlan.Layout Inspect(FixedGraph graph);
    ICtcClassifier PackClassifier(ReadOnlySpan<float> weights, float[] bias, CancellationToken ct);
    ChannelsLastPlan? Prepare(FixedGraph graph, ChannelsLastPlan.Layout layout, GraphSlots slots, CancellationToken ct);
}

/// <summary>An explicitly registered family module sharing only the bounded Paddle CTC implementation.</summary>
public sealed class PaddleCtcModule
{
    private readonly PaddleCtcDefinition[] _definitions;
    private readonly AdapterImpl _adapter;
    public PaddleCtcModule(params PaddleCtcDefinition[] definitions)
        : this(definitions, null) { }

    internal PaddleCtcModule(PaddleCtcDefinition[] definitions, IFp32RecognitionPlan? fp32Plan)
    {
        ArgumentNullException.ThrowIfNull(definitions);
        if (definitions.Length is < 1 or > 16) throw new ArgumentException("Module definition count.", nameof(definitions));
        if (fp32Plan is not null && definitions is not [{ Source: null, SupportsChannelsLast: true }])
            throw new ArgumentException("FP32 packing requires one pinned GGUF profile.", nameof(definitions));
        _definitions = definitions.ToArray();
        foreach (var definition in _definitions) { ArgumentNullException.ThrowIfNull(definition); definition.Validate(); }
        if (_definitions.Select(d => d.Architecture).Distinct(StringComparer.Ordinal).Count() != 1 ||
            _definitions.Select(d => d.Profile).Distinct(StringComparer.Ordinal).Count() != _definitions.Length)
            throw new ArgumentException("Module architectures must agree and profile IDs must be unique.");
        _adapter = new(_definitions, fp32Plan);
    }
    public ModelAdapter Adapter => _adapter;
    /// <summary>Loads a model and a reusable, exclusive session. Dispose the session to release both.</summary>
    public IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => OwnedRecognitionSession.Load(path, Adapter, CreateRecognitionSession, cancellationToken, fp32: _adapter.HasFp32Plan);

    /// <summary>Exclusive synchronous session. Keep the input pixels stable until Run returns.
    /// For queued work and deadlines, use CreateSession with a copied snapshot.</summary>
    public IOcrRecognitionSession CreateRecognitionSession(LoadedModel model)
    {
        var lease = AcquireLease(model);
        try { return new PaddleCtcRecognitionSession(model, lease); }
        catch { lease.Dispose(); throw; }
    }

    internal ModelLease<FixedGraphPlanProfile, FixedGraphConstants> AcquireLease(LoadedModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model.AcquireSessionLease(_adapter);
    }

    public IReadOnlyList<PaddleCtcDefinition> Definitions => Array.AsReadOnly(_definitions);

    /// <summary>Copies only packed pixel rows; caller memory must remain valid/unchanged until return.</summary>
    public PaddleCtcImageSnapshot CopyImage(in ImageView image, int maxPixelBytes = 16 * 1024 * 1024, CancellationToken cancellationToken = default)
        => PaddleCtcImageSnapshot.CopyFrom(in image, maxPixelBytes, cancellationToken);
    public InferenceProgram<PaddleCtcImageSnapshot, OcrRecResult> CreateProgram(LoadedModel model, PaddleCtcObserver? observer = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.Descriptor.ValidatedProfile is not FixedGraphPlanProfile profile || !_definitions.Contains(profile.Definition))
            throw new EngineException(EngineError.UnsupportedProfile, "Loaded model does not belong to this Paddle CTC module.", "profile");
        return new PaddleCtcProgram(profile.Definition, observer is null ? profile.FastWorkspaceCapacity : profile.TraceCapacity, observer);
    }
    public InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> CreateSession(InferenceRuntime runtime, LoadedModel model,
        InferenceSessionOptions? options = null, PaddleCtcObserver? observer = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (options?.KvCacheLayout is not null) throw new ArgumentException("CTC recognition does not use KV cache.", nameof(options));
        return runtime.CreateSession(model, Adapter, CreateProgram(model, observer), options);
    }
    private sealed class AdapterImpl(PaddleCtcDefinition[] definitions, IFp32RecognitionPlan? fp32Plan)
        : ModelAdapter<FixedGraphPlanProfile, FixedGraphConstants>(definitions[0].Architecture, 32 * 1024 * 1024, 64)
    {
        internal bool HasFp32Plan => fp32Plan is not null;
        private readonly PaddleSource? _source = definitions.Length == 1 ? definitions[0].Source : null;
        public override string? SafetensorsModelType => _source?.ModelType;
        public override IReadOnlyList<string> GgufAliases => _source?.Aliases ?? base.GgufAliases;

        protected override FixedGraphPlanProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
        {
            if (_source is not null && (context.Document.FileFormat == ModelFileFormat.Safetensors ||
                context.Document.Metadata["general.architecture"].Value as string != Architecture))
                return FixedGraphPlanProfile.ValidateSource(context, definitions[0], _source, cancellationToken);
            string? id = context.Document.Metadata.TryGetValue("maomi.profile", out var value) ? value.Value as string : null;
            var definition = definitions.SingleOrDefault(d => d.Profile == id);
            if (definition is not null) return FixedGraphPlanProfile.Validate(context, definition, cancellationToken, fp32Plan);
            context.Diagnostics.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "No exact registered small OCR export matches this profile.");
            return null;
        }
        protected override FixedGraphConstants BuildConstants(FixedGraphPlanProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
            => profile.BuildConstants(context, cancellationToken, fp32Plan);
    }
}
