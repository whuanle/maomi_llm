using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Inference;

// Bounded Core pool; an admitted task claims one arena across yields. Never session-owned.
internal sealed class InferenceScratch : IDisposable
{
    internal volatile bool Claimed; // writes protected by Runtime.Gate
    private readonly object _gate = new();
    private byte[] _bytes = [];
    private MemoryReservation? _allowance;
    private bool _rented;
    private bool _dirty;
    private int _rentLength;
    internal long Claim(int bytes)
    {
        lock (_gate)
        {
            if (Claimed || _rented) throw new InvalidOperationException("Arena already claimed.");
            Claimed = true;
            if (_bytes.Length >= bytes) return 0;
            // No borrower owns an idle arena. Release its old capacity before admitting a replacement.
            _bytes.AsSpan().Clear(); _bytes = []; _allowance?.Dispose(); _allowance = null;
            return checked((long)bytes + 128);
        }
    }
    internal byte[] Rent(int bytes, MemoryReservation admitted)
    {
        lock (_gate)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(bytes);
            if (_rented) throw new InvalidOperationException("Scratch already rented.");
            if (_bytes.Length < bytes)
            {
                _bytes.AsSpan().Clear(); _bytes = []; _allowance?.Dispose(); _allowance = null;
                MemoryReservation allowance = admitted.Split(checked((long)bytes + 128));
                try { _bytes = new byte[bytes]; _allowance = allowance; }
                catch { allowance.Dispose(); throw; }
            }
            // New arrays are zeroed. ExecuteStep returns the entire writable prefix
            // in a finally block, even on cancellation, failure or yield. The rest of
            // an oversized buffer is inaccessible through InferenceContext.
            _rentLength = bytes;
            _rented = true;
            _dirty = true;
            return bytes == 0 ? [] : _bytes;
        }
    }
    internal void Return(bool clear = true)
    {
        lock (_gate)
        {
            if (!_rented) throw new InvalidOperationException("Scratch is not rented.");
            if (clear) { _bytes.AsSpan(0, _rentLength).Clear(); _dirty = false; }
            _rented = false;
        }
    }
    internal void Release()
    {
        lock (_gate)
        {
            if (_rented) throw new InvalidOperationException("Scratch still rented.");
            if (_dirty) { _bytes.AsSpan(0, _rentLength).Clear(); _dirty = false; }
            _rentLength = 0;
            Claimed = false;
        }
    }
    public void Dispose()
    {
        lock (_gate)
        {
            if (_rented || Claimed) return;
            _bytes.AsSpan().Clear(); _bytes = []; _allowance?.Dispose(); _allowance = null;
        }
    }
}
