using System.Runtime.InteropServices;

// Benchmark only. Input is the hash-checked non-oriented JPEG corpus. Each worker
// owns a single decoder for its entire run, eliminating handle construction per image.
internal sealed unsafe partial class TurboReference : IDisposable
{
    private readonly nint _decoder;
    private readonly byte[]? _planes;

    public TurboReference(int capacity, bool planar)
    {
        if (planar)
            _planes = GC.AllocateUninitializedArray<byte>(capacity);
        _decoder = tj3InitVersion(1, 3002000);
        if (_decoder == 0)
            throw new InvalidOperationException("tj3InitVersion failed.");
    }

    public int Decode(ReadOnlySpan<byte> encoded, Span<byte> rgba)
    {
        fixed (byte* input = encoded)
        fixed (byte* output = rgba)
        fixed (byte* planes = _planes)
        {
            Check(tj3DecompressHeader(_decoder, input, (nuint)encoded.Length));
            int width = tj3Get(_decoder, 5);
            int height = tj3Get(_decoder, 6);
            if (width <= 0 || height <= 0 || (long)width * height * 4 > rgba.Length ||
                tj3Get(_decoder, 7) != 8)
                throw new InvalidDataException("Unexpected JPEG dimensions or precision.");
            if (_planes == null)
                Check(tj3Decompress8(_decoder, input, (nuint)encoded.Length, output, 0, 7));
            else
            {
                nuint required = tj3YUVBufSize(width, 1, height, tj3Get(_decoder, 4));
                if (required == 0 || required > (nuint)_planes.Length)
                    throw new InvalidDataException("Invalid planar buffer size.");
                Check(tj3DecompressToYUV8(_decoder, input, (nuint)encoded.Length, planes, 1));
                Check(tj3DecodeYUV8(_decoder, planes, 1, output, width, 0, height, 7));
            }
        }
        return rgba[0];
    }

    private static void Check(int status)
    {
        if (status != 0)
            throw new InvalidDataException("libjpeg-turbo could not decode the input.");
    }

    public void Dispose() => tj3Destroy(_decoder);

    [LibraryImport("turbojpeg")]
    private static partial nint tj3InitVersion(int type, int version);
    [LibraryImport("turbojpeg")]
    private static partial void tj3Destroy(nint handle);
    [LibraryImport("turbojpeg")]
    private static partial int tj3Get(nint handle, int option);
    [LibraryImport("turbojpeg")]
    private static partial int tj3DecompressHeader(nint handle, byte* data, nuint length);
    [LibraryImport("turbojpeg")]
    private static partial int tj3Decompress8(nint handle, byte* data, nuint length,
        byte* output, int pitch, int format);
    [LibraryImport("turbojpeg")]
    private static partial nuint tj3YUVBufSize(int width, int alignment, int height, int subsampling);
    [LibraryImport("turbojpeg")]
    private static partial int tj3DecompressToYUV8(nint handle, byte* data, nuint length,
        byte* planes, int alignment);
    [LibraryImport("turbojpeg")]
    private static partial int tj3DecodeYUV8(nint handle, byte* planes, int alignment,
        byte* output, int width, int pitch, int height, int format);
}
