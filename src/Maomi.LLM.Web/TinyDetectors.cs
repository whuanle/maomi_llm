using System.Collections.Concurrent;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

namespace Maomi.LLM.Web;

// The slot gate admits exactly as many callers as there are private workspaces.
// Each lease consumes one global OCR permit even while decoding the request.
internal sealed class TinyDetectors : IDisposable
{
    private readonly ModelLoader _loader;
    private readonly ConcurrentQueue<Worker> _free = new();

    // A detector is leased to exactly one synchronous request. A decoded view
    // never crosses the callback boundary and only copied boxes escape.
    internal sealed class Worker(PpOcrV6Detector detector, bool reuseRgb) : IDisposable
    {
        private byte[]? _rgb;
        internal PpOcrV6Box[] Detect(ReadOnlySpan<byte> bytes, bool singleThread, CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();
            var image = reuseRgb
                ? OcrImage.LoadInto(bytes, _rgb ??= GC.AllocateUninitializedArray<byte>(16 << 20), ct)
                : OcrImage.LoadEncoded(bytes, ct);
            return (singleThread ? detector.DetectSingleThread(image.AsView(), ct)
                : detector.Detect(image.AsView(), ct)).ToArray();
        }

        public void Dispose()
        {
            _rgb = null;
            detector.Dispose();
        }
    }

    internal TinyDetectors(string path, int count, bool reuseRgb, CancellationToken ct)
    {
        _loader = new(new()
        {
            MaxControlledBytes = 512L << 20, MaxSessions = count, MaxCpuConcurrency = count,
            CpuKernels = new() { AllowFp32Accumulation = true }
        });
        try
        {
            foreach (var session in PpOcrV6Runtime.LoadTinyDetectorSessions(_loader, path, count, ct))
                _free.Enqueue(new Worker(session, reuseRgb));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    internal T Run<T>(Func<object, bool, T> run, bool singleThread)
    {
        if (!_free.TryDequeue(out var session)) throw new InvalidOperationException("No free detector.");
        try { return run(session, singleThread); }
        finally { _free.Enqueue(session); }
    }

    public void Dispose()
    {
        while (_free.TryDequeue(out var session)) session.Dispose();
        _loader.CpuScheduler.Dispose();
    }
}
