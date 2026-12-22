using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
public static class PpOcrV4Runtime
{
    internal static readonly PpOcrV4Adapter Instance=new();
    public static ModelAdapter Adapter => Instance;
    /// <summary>Loads a model for sequential text-line recognition. Dispose the returned session when finished.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => OwnedRecognitionSession.Load(path, Adapter, CreatePpOcrV4RecSession, cancellationToken);
    /// <summary>Opt into FP32 accumulation and packed HWC convolution on AVX2/FMA CPUs.
    /// Results may differ from Load. Unsupported CPUs retain the portable implementation.</summary>
    public static IOcrRecognitionSession LoadFp32(string path, CancellationToken cancellationToken = default)
        => OwnedRecognitionSession.Load(path, Adapter, CreatePpOcrV4RecSession, cancellationToken, fp32: true);
    public static PpOcrV4RecSession CreatePpOcrV4RecSession(this LoadedModel model) => PpOcrV4RecSession.Create(model);
    /// <summary>Creates a reusable batch with one session per worker, bounded by the model's CPU scheduler.</summary>
    public static PpOcrV4RecBatch CreatePpOcrV4RecBatch(this LoadedModel model, int workers,
        CancellationToken cancellationToken = default) => new(model, workers, cancellationToken);
    /// <summary>Creates one lightweight Core session. Submit an explicitly owned snapshot; no legacy session or arena is created.</summary>
    public static InferenceSession<PpOcrV4ImageSnapshot, OcrRecResult> CreatePpOcrV4RecSession(
        this InferenceRuntime runtime, LoadedModel model, InferenceSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (options?.KvCacheLayout is not null) throw new ArgumentException("OCR recognition has no cross-request KV cache.", nameof(options));
        return runtime.CreateSession(model, Adapter, new PpOcrV4RecProgram(), options);
    }
}
internal sealed class PpOcrV4Adapter() : ModelAdapter<FixedGraphPlanProfile,FixedGraphConstants>("maomippocrv4",12*1024*1024,512)
{
    // <=230K plan JSON + 20K map; temporary compiled graph/arrays, hashes and dictionary validation bounded by 12 MiB (4 MiB parsed JSON + 4 MiB temporary graph/schema + 4 MiB diagnostics/hash/slack).
    protected override FixedGraphPlanProfile? Validate(ModelValidationContext context,CancellationToken ct) {
        var profile=FixedGraphPlanProfile.Validate(context,context.Diagnostics,ct);
        if (profile?.Profile==FixedGraphPlanProfile.Rec) return profile;
        if(profile is not null) context.Diagnostics.Add(EngineError.UnsupportedProfile,"maomi.profile",null,"Frozen OCR plan is valid; image execution is not activated yet.");
        return null;
    }
    protected override FixedGraphConstants BuildConstants(FixedGraphPlanProfile profile,ModelLoadContext context,CancellationToken ct) => profile.BuildConstants(context, ct);
}
