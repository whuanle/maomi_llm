using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using SkiaSharp;

internal static class ImageHeader
{
    internal const int MaxPixels = (16 << 20) / 3;

    // Use the same codec as OcrImage. EXIF orientation can swap axes but
    // preserves their product. Never trust dimensions sent by the client.
    internal static int ReadPixels(ReadOnlyMemory<byte> bytes)
    {
        if (!System.Runtime.InteropServices.MemoryMarshal.TryGetArray(bytes, out var segment) || segment.Array == null)
            throw new InvalidDataException("Expected an array-backed image");
        using var stream = new MemoryStream(segment.Array, segment.Offset, segment.Count, writable: false);
        using var codec = SKCodec.Create(stream) ?? throw new InvalidDataException("Invalid image header");
        var info = codec.Info;
        if (info.Width is < 1 or > 4096 || info.Height is < 1 or > 4096 ||
            info.Width * info.Height > MaxPixels)
            throw new InvalidDataException("Image exceeds OcrImage dimensions");
        return info.Width * info.Height;
    }
}

internal sealed class LineSchedule
{
    private readonly int[] _order;
    private readonly int[] _buckets;
    private readonly int _chunkSize;
    private readonly int _workerLimit;
    private readonly Lock _gate = new();
    private int _next, _running;
    private bool _queued = true;

    public int Chunks { get; private set; }
    public int Moved { get; }
    public int PeakWorkers { get; private set; }

    internal LineSchedule(IReadOnlyList<PpOcrV6Box> boxes, int width, int chunkSize, int workerLimit)
    {
        _workerLimit = workerLimit;
        _chunkSize = chunkSize;
        _buckets = new int[boxes.Count];
        _order = new int[boxes.Count];
        if (width == 0)
        {
            for (int i = 0; i < boxes.Count; ++i) _order[i] = i;
            return;
        }

        // Stable counting sort, longest effective widths first. The input
        // tensor is still 48x320. This changes scheduling only, never padding.
        Span<int> offsets = stackalloc int[(320 + width - 1) / width];
        offsets.Clear();
        for (int i = 0; i < boxes.Count; ++i)
        {
            var b = boxes[i];
            int effective = Math.Min(320, (48 * b.Width + b.Height - 1) / b.Height);
            int bucket = (effective - 1) / width;
            _buckets[i] = bucket;
            ++offsets[bucket];
        }
        int start = 0;
        for (int i = offsets.Length - 1; i >= 0; --i)
        {
            int count = offsets[i];
            offsets[i] = start;
            start += count;
        }
        for (int i = 0; i < boxes.Count; ++i)
        {
            int destination = offsets[_buckets[i]]++;
            _order[destination] = i;
            if (i != destination) Moved++;
        }
    }

    internal int Index(int position) => _order[position];

    internal (int Start, int End, bool SubmitNext) Take()
    {
        lock (_gate)
        {
            _queued = false;
            int start = _next++;
            int bucket = _buckets[_order[start]];
            while (_next < _order.Length && _next - start < _chunkSize && _buckets[_order[_next]] == bucket)
                ++_next;
            ++Chunks;
            PeakWorkers = Math.Max(PeakWorkers, ++_running);
            return (start, _next, TryQueue());
        }
    }

    internal bool Finish()
    {
        lock (_gate)
        {
            --_running;
            return TryQueue();
        }
    }

    // At most one queued token per page. Reserve it while holding the lock,
    // then write to the channel outside it. All pending claims count toward
    // the per-page cap, including workers still waiting for a CPU permit.
    private bool TryQueue()
    {
        if (_queued || _running >= _workerLimit || _next == _order.Length) return false;
        _queued = true;
        return true;
    }
}
