namespace Maomi.LLM.Runtime.Models.Ocr.Pleias;

public sealed class PleiasReader : IDisposable
{
    private readonly PleiasRuntimeOptions _options;
    private PleiasPythonWorker? _worker;

    internal PleiasReader(string bundle, PleiasRuntimeOptions options, CancellationToken cancellationToken)
    {
        _options = options;
        _worker = new PleiasPythonWorker(bundle, options, cancellationToken);
    }

    public string RuntimeName => CurrentWorker.RuntimeName;
    public string RuntimeVersion => CurrentWorker.RuntimeVersion;
    public string BundleName => CurrentWorker.BundleName;

    public PleiasOcrResult Recognize(in ImageView image, PleiasRecognitionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        image.Validate();
        options ??= _options.Recognition;
        PleiasRuntime.ValidateRecognitionOptions(options);
        cancellationToken.ThrowIfCancellationRequested();
        byte[] pixels = image.CopyPackedPixels(cancellationToken: cancellationToken);
        string pageId = "page";
        return CurrentWorker.Recognize(image.Width, image.Height, (int)image.Format, pixels,
            pageId, options, cancellationToken);
    }

    public void Dispose() => Interlocked.Exchange(ref _worker, null)?.Dispose();

    private PleiasPythonWorker CurrentWorker => Volatile.Read(ref _worker) ?? throw new ObjectDisposedException(nameof(PleiasReader));
}
