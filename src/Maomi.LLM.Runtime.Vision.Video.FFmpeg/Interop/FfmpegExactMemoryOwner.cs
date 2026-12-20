using System.Buffers;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal sealed class FfmpegExactMemoryOwner : IMemoryOwner<byte>
{
    private const int MaximumLength = 16 << 20;
    private byte[]? _array;
    private readonly int _length;

    private FfmpegExactMemoryOwner(byte[] array, int length)
    {
        _array = array;
        _length = length;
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

    internal static FfmpegExactMemoryOwner Rent(int length)
    {
        if (length <= 0 || length > MaximumLength)
            throw new ArgumentOutOfRangeException(nameof(length));
        return new FfmpegExactMemoryOwner(ArrayPool<byte>.Shared.Rent(length), length);
    }

    public void Dispose()
    {
        byte[]? array = Interlocked.Exchange(ref _array, null);
        if (array is not null)
            ArrayPool<byte>.Shared.Return(array, clearArray: false);
    }
}
