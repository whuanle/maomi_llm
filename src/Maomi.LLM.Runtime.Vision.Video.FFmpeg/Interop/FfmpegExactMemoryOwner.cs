using System.Buffers;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal sealed class FfmpegExactMemoryOwner : IMemoryOwner<byte>
{
    private const int MaximumLength = 16 << 20;
    private byte[]? _array;
    private readonly int _length;
    private readonly FfmpegFramePool? _pool;

    private FfmpegExactMemoryOwner(byte[] array, int length, FfmpegFramePool? pool)
    {
        _array = array;
        _length = length;
        _pool = pool;
    }

    public Memory<byte> Memory
    {
        get
        {
            byte[] array = Volatile.Read(ref _array)
                ?? throw new ObjectDisposedException(nameof(FfmpegExactMemoryOwner));
            return array.AsMemory(0, _length);
        }
    }

    internal static FfmpegExactMemoryOwner Rent(int length, FfmpegFramePool? pool = null)
    {
        if (length <= 0 || length > MaximumLength)
            throw new ArgumentOutOfRangeException(nameof(length));
        byte[] array = pool is null ? ArrayPool<byte>.Shared.Rent(length) : pool.Rent(length);
        return new FfmpegExactMemoryOwner(array, length, pool);
    }

    public void Dispose()
    {
        byte[]? array = Interlocked.Exchange(ref _array, null);
        if (array is null)
            return;
        if (_pool is null)
            ArrayPool<byte>.Shared.Return(array, clearArray: false);
        else
            _pool.Return(array);
    }
}

// Async decoding and inference can return large arrays on different pool threads.
// Keep at most two buffers per decoder, independent of the thread count. Outstanding
// owners remain valid after teardown and their late returns cannot repopulate the pool.
internal sealed class FfmpegFramePool : IDisposable
{
    private readonly object _gate = new();
    private readonly Stack<byte[]> _buffers = new(2);
    private bool _disposed;

    internal byte[] Rent(int length)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_buffers.TryPop(out byte[]? buffer) && buffer.Length >= length)
                return buffer;
        }
        // Keep SIMD tail padding private. The owner exposes only the exact RGB extent.
        return GC.AllocateUninitializedArray<byte>(checked(length + 64));
    }

    internal void Return(byte[] buffer)
    {
        lock (_gate)
        {
            if (!_disposed && _buffers.Count < 2)
                _buffers.Push(buffer);
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _disposed = true;
            _buffers.Clear();
        }
    }
}
