namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Synchronous borrowed-image recognition. Model families define their own input and confidence semantics.</summary>
public interface IOcrRecognitionSession : IDisposable
{
    OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default);
}
