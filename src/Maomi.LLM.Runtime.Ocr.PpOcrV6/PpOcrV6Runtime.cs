using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

/// <summary>Explicit PP-OCRv6 Tiny recognition module; accepts only the pinned offline GGUF exports.</summary>
public static class PpOcrV6Runtime
{
    public static PaddleCtcModule Module { get; } = new(
        new PaddleCtcDefinition("maomippocrv6", "maomi.ppocrv6.tiny.rec.bench.f32.v1", "2868a5ad3d48e795333e879fb40925cabce2337cd28730fd56ac0f2df2b87e54", 37324, "835b6b0e5661b2b69cd062d4ee865431c6abf94f010f5d48b3272393e7cb0077", "f1c4aabb43fd6710e052c90bffdc68e19b407e220fc12728661ecaa1a1a1b12f", "68efed1f8b99f3b19f78423f28a5ae10e5ad4607f9fb11565af2b2cf82a56059", 6906, 82, 114, 11, "x", "fetch_name_0") { SupportsChannelsLast = true });
    public static ModelAdapter Adapter => Module.Adapter;
    /// <summary>Loads a model for sequential text-line recognition. Dispose the returned session when finished.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => Module.Load(path, cancellationToken);

    public static InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> CreatePpOcrV6RecSession(
        this InferenceRuntime runtime, LoadedModel model, InferenceSessionOptions? options = null, PaddleCtcObserver? observer = null)
        => Module.CreateSession(runtime, model, options, observer);
}
