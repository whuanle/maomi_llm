#if OCR_REUSE_RGB
using Maomi.LLM.Runtime.Models.Ocr;

// Local to this host. Unlike a process-wide pool, capacity follows the
// admitted page limit and unused buffers can be released on shutdown.
internal sealed class RgbPagePool : IDisposable
{
    private const int Bytes = 16 << 20;
    private readonly int _limit;
    private readonly Stack<byte[]> _free;
    private int _inUse;
    private bool _closed;

    internal RgbPagePool(int pages)
    {
        _limit = pages;
        _free = new Stack<byte[]>(pages);
    }

    internal int InUse { get { lock (_free) return _inUse; } }
    internal long CapacityBytes { get { lock (_free) return (long)(_inUse + _free.Count) * Bytes; } }

    internal Lease Rent()
    {
        lock (_free)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            if (_inUse >= _limit) throw new InvalidOperationException("Missing active page admission.");
            if (!_free.TryPop(out var data))
                data = GC.AllocateUninitializedArray<byte>(Bytes);
            _inUse++;
            return new Lease(this, data);
        }
    }

    private void Return(byte[] data)
    {
        lock (_free)
        {
            _inUse--;
            _free.Push(data);
        }
    }

    public void Dispose()
    {
        lock (_free)
        {
            if (_inUse != 0) throw new InvalidOperationException("Page readers still hold RGB memory.");
            _closed = true;
            _free.Clear();
        }
    }

    internal sealed class Lease(RgbPagePool owner, byte[] data) : IDisposable
    {
        private byte[]? _bytes = data;

        // No access to the uninitialized tail escapes this private pool.
        internal OcrImage Decode(ReadOnlySpan<byte> encoded, CancellationToken ct) =>
            OcrImage.LoadInto(encoded, _bytes ?? throw new ObjectDisposedException(nameof(Lease)), ct);

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _bytes, null) is { } bytes) owner.Return(bytes);
        }
    }
}
#endif
