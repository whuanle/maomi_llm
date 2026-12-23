using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal sealed class OwnedRecognitionSession(ModelHandle<IOcrRecognitionSession> handle) : IOcrRecognitionSession
{
    internal static IOcrRecognitionSession Load(string path, ModelAdapter adapter,
        Func<LoadedModel, IOcrRecognitionSession> createSession, CancellationToken cancellationToken)
        => Load(path, adapter, createSession, cancellationToken, fp32: false);

    internal static IOcrRecognitionSession Load(string path, ModelAdapter adapter,
        Func<LoadedModel, IOcrRecognitionSession> createSession, CancellationToken cancellationToken, bool fp32)
        => new OwnedRecognitionSession(ModelHandle<IOcrRecognitionSession>.Load(path,
            new() { MaxControlledBytes = 512L << 20, MaxSessions = 1, CpuKernels = new() { AllowFp32Accumulation = fp32 } }, new(adapter), createSession, cancellationToken));

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
        => handle.Session.Run(in image, cancellationToken);

    public void Dispose() => handle.Dispose();
}
