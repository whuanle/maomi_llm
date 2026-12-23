using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;

/// <summary>Explicit PP-OCRv3 recognition module; accepts only the pinned offline GGUF exports.</summary>
public static class PpOcrV3Runtime
{
    public static PaddleCtcModule Module { get; } = new(
        new PaddleCtcDefinition("maomippocrv3", "maomi.ppocrv3.rec.en.f32.v1", "64d37724da94dec66e148c2a0e005eb1b101fad8df05c0353281b15e331c14d2", 146484, "7fd5341fd122f78870a9e9e76a95dd8808fcf70f13d3ad9769369360a74643ee", "26c7ddb9be5e08febb6d68ae853b8afd976b77a4be2c34b325ef930f4f29772c", "2144580e9aa71d42c02741aaa5804356de165fb3ee43e7fc15c07a4c016820f8", 97, 107, 275, 12, "x", "softmax_2.tmp_0") { SupportsChannelsLast = true, CompactMinimumChannels = 64 },
        new PaddleCtcDefinition("maomippocrv3", "maomi.ppocrv3.rec.zh.f32.v1", "6d7dc9983a1884ca5a7d82f1e7714ea43d8e6a9e94438fde4a4393a6f620d6fb", 146762, "d31cb362a3f4183c075620ab64dc74acfc4ee1c28ab83d26a03166bb9abc13a5", "473725c5b2a540af70f85a3275e3c92c3406acaeb8fdba977f7337f81e244013", "1ecc84b5a25d0c2f4e45cf88ba89da4e4ddf032d772ba1d8a72d989a4ba2867d", 6625, 107, 275, 12, "x", "softmax_5.tmp_0") { SupportsChannelsLast = true, CompactMinimumChannels = 64 });
    public static ModelAdapter Adapter => Module.Adapter;
    /// <summary>Loads a model for sequential text-line recognition. Dispose the returned session when finished.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => Module.Load(path, cancellationToken);

    public static InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> CreatePpOcrV3RecSession(
        this InferenceRuntime runtime, LoadedModel model, InferenceSessionOptions? options = null, PaddleCtcObserver? observer = null)
        => Module.CreateSession(runtime, model, options, observer);
}
