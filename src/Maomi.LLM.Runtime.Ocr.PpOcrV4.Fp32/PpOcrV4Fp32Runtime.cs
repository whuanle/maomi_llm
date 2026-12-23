using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

/// <summary>Frozen PP-OCRv4 recognition model with FP32 accumulation on compatible CPUs.</summary>
public static class PpOcrV4Fp32Runtime
{
    /// <summary>Creates exclusive image sessions and queued inference programs sharing one loaded model.</summary>
    public static PaddleCtcModule Module { get; } = new([new PaddleCtcDefinition(
        Architecture: "maomippocrv4",
        Profile: "maomi.ppocrv4.rec.f32.v1",
        PlanSha256: "92b5910370c86e3bdc653488f27258019452206a2fa91e4a61ff0c7cc88c1c2c",
        PlanBytes: 221453,
        StaticSha256: "e0fc7a260267ff8c1ed9cd7f77410d3fcafee6bc10c132bfb8ba00451e6c06ec",
        MapSha256: "05180a03ae599b41be3cb3995515fe8ccc26dbb77f515d8a93e2c11be0a15f60",
        DictionarySha256: "1ecc84b5a25d0c2f4e45cf88ba89da4e4ddf032d772ba1d8a72d989a4ba2867d",
        Classes: 6625, TensorCount: 196, NodeCount: 365, Opset: 12,
        InputName: "x", OutputName: "softmax_11.tmp_0")
        { SupportsChannelsLast = true }], new RecognitionPlan());

    /// <summary>When registering this adapter manually, enable CpuKernels.AllowFp32Accumulation on the loader.</summary>
    public static ModelAdapter Adapter => Module.Adapter;

    /// <summary>Creates an exclusive tensor session for all 40 × 6625 probabilities.
    /// The model must have been loaded with this package's adapter.</summary>
    public static PpOcrV4ProbabilitySession CreateProbabilitySession(LoadedModel model,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var lease = Module.AcquireLease(model);
        try { return new PpOcrV4ProbabilitySession(model, lease, cancellationToken); }
        catch { lease.Dispose(); throw; }
    }

    /// <summary>Loads an exclusive line reader. Dispose the reader to release the session and its model.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
        => Module.Load(path, cancellationToken);
}
