using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

/// <summary>PP-OCRv6 text-line recognition. The legacy adapter and queued sessions target Tiny.</summary>
public static class PpOcrV6Runtime
{
    public static PaddleCtcModule Module { get; } = new(
        new PaddleCtcDefinition("maomippocrv6", "maomi.ppocrv6.tiny.rec.bench.f32.v1", "2868a5ad3d48e795333e879fb40925cabce2337cd28730fd56ac0f2df2b87e54", 37324, "835b6b0e5661b2b69cd062d4ee865431c6abf94f010f5d48b3272393e7cb0077", "f1c4aabb43fd6710e052c90bffdc68e19b407e220fc12728661ecaa1a1a1b12f", "68efed1f8b99f3b19f78423f28a5ae10e5ad4607f9fb11565af2b2cf82a56059", 6906, 82, 114, 11, "x", "fetch_name_0") { SupportsChannelsLast = true, CompactMinimumChannels = 64, Source = new RecognitionSource() });
    public static ModelAdapter Adapter => Module.Adapter;
    /// <summary>Loads a model for sequential text-line recognition. Dispose the returned session when finished.</summary>
    public static IOcrRecognitionSession Load(string path, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var profile = V6Profile.Find(path);
        if (profile is null) return Module.Load(path, cancellationToken);
        if (profile.Detector) throw new EngineException(EngineError.UnsupportedProfile, "Use LoadDetector for detection weights.");
        return new SvtrRecognitionSession(path, profile, cancellationToken);
    }

    /// <summary>Create independent 640px detectors sharing one verified Tiny FP32 model.
    /// Dispose every returned detector before disposing the caller-owned scheduler.</summary>
    public static PpOcrV6Detector[] LoadTinyDetectorSessions(ModelLoader loader, string path, int count,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        if (count < 1 || count > loader.CpuScheduler.MaxConcurrency || count > loader.Budget.SessionCapacity)
            throw new ArgumentOutOfRangeException(nameof(count));
        using var model = Tiny.Det.Fp32.TinyDetectorFp32.Load(loader, path, cancellationToken);
        var sessions = new PpOcrV6Detector[count];
        try
        {
            for (int i = 0; i < count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                sessions[i] = new(loader, model);
            }
            return sessions;
        }
        catch
        {
            foreach (var session in sessions) session?.Dispose();
            throw;
        }
    }

    /// <summary>Loads an official Tiny or Small ONNX text detector. Input side must be a multiple of 32.</summary>
    public static PpOcrV6Detector LoadDetector(string path, int side = 640, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (side is < 128 or > 640 || side % 32 != 0) throw new ArgumentOutOfRangeException(nameof(side));
        if (V6Profile.Find(path) is not { Detector: true } profile)
            throw new EngineException(EngineError.UnsupportedProfile, "Expected a PP-OCRv6 Tiny or Small ONNX detector.");
        return new PpOcrV6Detector(path, profile, side, cancellationToken);
    }

    public static InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> CreatePpOcrV6RecSession(
        this InferenceRuntime runtime, LoadedModel model, InferenceSessionOptions? options = null, PaddleCtcObserver? observer = null)
        => Module.CreateSession(runtime, model, options, observer);
}
