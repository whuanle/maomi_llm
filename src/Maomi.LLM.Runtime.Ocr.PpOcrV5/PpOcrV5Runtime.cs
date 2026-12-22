using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

/// <summary>Explicit PP-OCRv5 recognition module; accepts pinned Safetensors and GGUF weights.</summary>
public static class PpOcrV5Runtime
{
    public static PaddleCtcModule Module { get; } = new(
        new PaddleCtcDefinition("maomippocrv5", "maomi.ppocrv5.mobile.rec.f32.v1", "2f810a24205a4b6c034b5dd304f2fb1da49aa26129a79dfef14cb6b8a773b190", 185349, "4ebe8309a6e964c800a623c42899d839f8bcdac74cedc7422b8efe524753f87a", "b4be2a55822e1014775bbab05cd6d4bfaaf872aada90dba819d94e14313ebc1b", "7b43d4dd1cc051e5f074dff8a0c9bc2c62e1e7e823991c9bc6aecf17b8409f7c", 18385, 192, 309, 11, "x", "fetch_name_0") { SupportsChannelsLast = true, CompactMinimumChannels = 64, Source = new RecognitionSource() });
    public static ModelAdapter Adapter => Module.Adapter;
    /// <summary>Loads a model for sequential text-line recognition. Dispose the returned session when finished.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => Module.Load(path, cancellationToken);

    public static InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> CreatePpOcrV5RecSession(
        this InferenceRuntime runtime, LoadedModel model, InferenceSessionOptions? options = null, PaddleCtcObserver? observer = null)
        => Module.CreateSession(runtime, model, options, observer);
}
