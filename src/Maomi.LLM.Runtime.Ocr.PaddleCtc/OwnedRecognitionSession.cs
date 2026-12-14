using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal sealed class OwnedRecognitionSession(ModelHandle<IOcrRecognitionSession> handle) : IOcrRecognitionSession
{
    internal static IOcrRecognitionSession Load(string path, ModelAdapter adapter,
        Func<LoadedModel, IOcrRecognitionSession> createSession, CancellationToken cancellationToken)
        => new OwnedRecognitionSession(ModelHandle<IOcrRecognitionSession>.Load(path,
            new() { MaxControlledBytes = 512L << 20, MaxSessions = 1 }, new(adapter), createSession, cancellationToken));

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
        => handle.Session.Run(in image, cancellationToken);

    public void Dispose() => handle.Dispose();
}
