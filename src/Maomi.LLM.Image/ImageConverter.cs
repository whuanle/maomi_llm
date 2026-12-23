using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Image;

/// <summary>Converts interleaved 8-bit model pixel formats without changing image geometry.</summary>
public static class ImageConverter
{
    private static readonly Vector256<byte> LeadingAlphaMask =
        Vector256.Create(0x000000ffu).AsByte();
    private static readonly Vector256<byte> TrailingAlphaMask =
        Vector256.Create(0xff000000u).AsByte();

    public static int PackedByteCount(int width, int height, ImagePixelFormat format)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        return checked(width * height * format.BytesPerPixel());
    }

    public static int RequiredStride(int width, ImagePixelFormat format)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        return checked(width * format.BytesPerPixel());
    }

    public static int RequiredExtent(int width, int height, int strideBytes,
        ImagePixelFormat format)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int rowBytes = checked(width * format.BytesPerPixel());
        if (strideBytes < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(strideBytes));
        return checked((height - 1) * strideBytes + rowBytes);
    }

    public static ImageBuffer Convert(in ImageView source, ImagePixelFormat destinationFormat,
        ImageConversionOptions options = default, CancellationToken cancellationToken = default)
    {
        source.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        byte[] pixels = new byte[PackedByteCount(source.Width, source.Height, destinationFormat)];
        Convert(in source, pixels, checked(source.Width * destinationFormat.BytesPerPixel()),
            destinationFormat, options, cancellationToken);
        return ImageBuffer.Create(pixels, source.Width, source.Height, destinationFormat);
    }

    public static void Convert(in ImageView source, Span<byte> destination, int destinationStride,
        ImagePixelFormat destinationFormat, ImageConversionOptions options = default,
        CancellationToken cancellationToken = default)
    {
        source.Validate();
        int destinationRowBytes = checked(source.Width * destinationFormat.BytesPerPixel());
        if (destinationStride < destinationRowBytes)
            throw new ArgumentOutOfRangeException(nameof(destinationStride));
        int required = RequiredExtent(source.Width, source.Height, destinationStride, destinationFormat);
        if (destination.Length < required)
            throw new ArgumentException("Destination buffer is shorter than the image extent.", nameof(destination));
        if (source.Pixels.Overlaps(destination))
            throw new ArgumentException("Source and destination buffers must not overlap.", nameof(destination));

        cancellationToken.ThrowIfCancellationRequested();
        if (source.Format == destinationFormat)
        {
            CopyRows(in source, destination, destinationStride, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return;
        }

        if (TryPermuteAlphaFormats(in source, destination, destinationStride, destinationFormat,
            cancellationToken))
        {
            cancellationToken.ThrowIfCancellationRequested();
            return;
        }

        if (TryDiscardAlpha(in source, destination, destinationStride, destinationFormat,
            cancellationToken))
        {
            cancellationToken.ThrowIfCancellationRequested();
            return;
        }

        if (destinationFormat == ImagePixelFormat.Gray8 &&
            source.Format is ImagePixelFormat.Rgb24 or ImagePixelFormat.Bgr24 &&
            source.Width >= 8 && Ssse3.IsSupported)
        {
            ConvertRgbToGray(in source, destination, destinationStride, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return;
        }

        if (TryConvertOpaqueToGray(in source, destination, destinationStride,
            destinationFormat, cancellationToken))
        {
            cancellationToken.ThrowIfCancellationRequested();
            return;
        }

        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> input = source.Pixels.Slice(y * source.StrideBytes);
            Span<byte> output = destination[(y * destinationStride)..];
            ConvertRow(input, output, source.Width, source.Format, destinationFormat, options);
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static void CopyRows(in ImageView source, Span<byte> destination, int destinationStride,
        CancellationToken cancellationToken)
    {
        int rowBytes = checked(source.Width * source.BytesPerPixel);
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            source.Pixels.Slice(y * source.StrideBytes, rowBytes)
                .CopyTo(destination.Slice(y * destinationStride, rowBytes));
        }
    }

    private static void ConvertRow(ReadOnlySpan<byte> source, Span<byte> destination, int width,
        ImagePixelFormat sourceFormat, ImagePixelFormat destinationFormat,
        ImageConversionOptions options)
    {
        int sourceStep = sourceFormat.BytesPerPixel();
        int destinationStep = destinationFormat.BytesPerPixel();
        bool sourceAlpha = sourceFormat is ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
            ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32;
        bool destinationAlpha = destinationFormat is ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
            ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32;

        int sourceOffset = 0;
        int destinationOffset = 0;
        for (int x = 0; x < width; x++, sourceOffset += sourceStep,
            destinationOffset += destinationStep)
        {
            ReadPixel(source.Slice(sourceOffset, sourceStep), sourceFormat,
                out byte red, out byte green, out byte blue, out byte alpha);
            if (sourceAlpha && !destinationAlpha)
            {
                red = Composite(red, options.BackgroundRed, alpha);
                green = Composite(green, options.BackgroundGreen, alpha);
                blue = Composite(blue, options.BackgroundBlue, alpha);
            }

            Span<byte> target = destination.Slice(destinationOffset, destinationStep);
            if (destinationFormat == ImagePixelFormat.Gray8)
            {
                target[0] = (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
                continue;
            }

            WriteRgb(target, destinationFormat, red, green, blue,
                destinationAlpha ? alpha : (byte)255);
        }
    }

    private static bool TryPermuteAlphaFormats(in ImageView source, Span<byte> destination,
        int destinationStride, ImagePixelFormat destinationFormat,
        CancellationToken cancellationToken)
    {
        if (!IsFourChannel(source.Format) || !IsFourChannel(destinationFormat) ||
            !Avx2.IsSupported || source.Width < 8)
            return false;

        Span<byte> maskBytes = stackalloc byte[32];
        Span<int> sourceChannels = stackalloc int[4];
        ChannelOffsets(source.Format, sourceChannels);
        Span<byte> destinationChannels = stackalloc byte[4];
        ChannelOrder(destinationFormat, destinationChannels);
        for (int byteIndex = 0; byteIndex < maskBytes.Length; byteIndex++)
        {
            int laneByte = byteIndex % 16;
            int pixel = laneByte / 4;
            int channel = destinationChannels[laneByte % 4];
            maskBytes[byteIndex] = (byte)(pixel * 4 + sourceChannels[channel]);
        }

        Vector256<byte> mask = Vector256.Create(maskBytes);
        int completeBytes = checked(source.Width / 8 * 32);
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> inputRow = source.Pixels.Slice(y * source.StrideBytes, source.Width * 4);
            Span<byte> outputRow = destination.Slice(y * destinationStride, source.Width * 4);
            ReadOnlySpan<Vector256<byte>> inputVectors =
                MemoryMarshal.Cast<byte, Vector256<byte>>(inputRow[..completeBytes]);
            Span<Vector256<byte>> outputVectors =
                MemoryMarshal.Cast<byte, Vector256<byte>>(outputRow[..completeBytes]);
            for (int index = 0; index < inputVectors.Length; index++)
                outputVectors[index] = Avx2.Shuffle(inputVectors[index], mask);

            if (completeBytes != inputRow.Length)
            {
                ConvertRow(inputRow[completeBytes..], outputRow[completeBytes..],
                    (inputRow.Length - completeBytes) / 4, source.Format, destinationFormat, default);
            }
        }
        return true;
    }

    private static bool TryDiscardAlpha(in ImageView source, Span<byte> destination,
        int destinationStride, ImagePixelFormat destinationFormat,
        CancellationToken cancellationToken)
    {
        if (!IsFourChannel(source.Format) || destinationFormat is not
                (ImagePixelFormat.Rgb24 or ImagePixelFormat.Bgr24) || source.Width < 4 ||
            !Ssse3.IsSupported)
            return false;

        Span<int> sourceChannels = stackalloc int[4];
        ChannelOffsets(source.Format, sourceChannels);
        byte alphaOffset = (byte)sourceChannels[3];
        Span<byte> x86Mask = stackalloc byte[16];
        x86Mask.Fill(0xff);
        int firstChannel = destinationFormat == ImagePixelFormat.Rgb24 ? 0 : 2;
        int channelStep = destinationFormat == ImagePixelFormat.Rgb24 ? 1 : -1;
        for (int pixel = 0; pixel < 4; pixel++)
        {
            int destinationPixel = pixel * 3;
            for (int channel = 0; channel < 3; channel++)
                x86Mask[destinationPixel + channel] =
                    (byte)(pixel * 4 + sourceChannels[firstChannel + channel * channelStep]);
        }

        if (Avx2.IsSupported && source.Width >= 8)
            return DiscardOpaqueAlpha(in source, destination, destinationStride,
                Vector256.Create(Vector128.Create(x86Mask), Vector128.Create(x86Mask)),
                alphaOffset == 0 ? LeadingAlphaMask : TrailingAlphaMask, cancellationToken);

        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> inputRow = source.Pixels.Slice(y * source.StrideBytes, source.Width * 4);
            if (!IsRowOpaque(inputRow, alphaOffset))
                return false;

            Span<byte> outputRow = destination.Slice(y * destinationStride, source.Width * 3);
            Vector128<byte> mask = Vector128.Create(x86Mask);
            int simdPixels = (source.Width - 4) / 4 * 4;
            for (int pixel = 0; pixel < simdPixels; pixel += 4)
            {
                Vector128<byte> input = MemoryMarshal.Read<Vector128<byte>>(
                    inputRow.Slice(pixel * 4));
                Vector128<byte> output = Ssse3.Shuffle(input, mask);
                MemoryMarshal.Write(outputRow.Slice(pixel * 3), output);
            }
            ConvertRow(inputRow.Slice(simdPixels * 4), outputRow.Slice(simdPixels * 3),
                source.Width - simdPixels, source.Format, destinationFormat, default);
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool DiscardOpaqueAlpha(in ImageView source, Span<byte> destination,
        int stride, Vector256<byte> shuffle, Vector256<byte> alpha, CancellationToken cancellationToken)
    {
        var order = Vector256.Create(0, 1, 2, 4, 5, 6, 3, 7);
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var row = source.Pixels.Slice(y * source.StrideBytes, source.Width * 4);
            var output = destination.Slice(y * stride, source.Width * 3);
            int block = 0;
            ref byte inputStart = ref MemoryMarshal.GetReference(row);
            ref byte outputStart = ref MemoryMarshal.GetReference(output);
            // Each store writes 24 RGB bytes and eight spare bytes overwritten by
            // the next block. Leave at least three pixels for the bounded tail.
            for (; block <= source.Width - 35; block += 32)
            {
                nuint src = (nuint)block * 4;
                var a = Vector256.LoadUnsafe(ref inputStart, src);
                var b = Vector256.LoadUnsafe(ref inputStart, src + 32);
                var c = Vector256.LoadUnsafe(ref inputStart, src + 64);
                var d = Vector256.LoadUnsafe(ref inputStart, src + 96);
                if (((a & b & c & d) & alpha) != alpha)
                    return false;

                nuint dst = (nuint)block * 3;
                PackRgb(a, shuffle, order).StoreUnsafe(ref outputStart, dst);
                PackRgb(b, shuffle, order).StoreUnsafe(ref outputStart, dst + 24);
                PackRgb(c, shuffle, order).StoreUnsafe(ref outputStart, dst + 48);
                PackRgb(d, shuffle, order).StoreUnsafe(ref outputStart, dst + 72);
            }
            for (; block < source.Width; block += 8)
            {
                // Overlap the tail to keep reads and stores inside the logical row.
                int x = Math.Min(block, source.Width - 8);
                var input = MemoryMarshal.Read<Vector256<byte>>(row[(4 * x)..]);
                if ((input & alpha) != alpha)
                    return false; // The caller recomputes every row with alpha compositing.
                var rgb = PackRgb(input, shuffle, order);
                MemoryMarshal.Write(output[(3 * x)..], rgb.GetLower());
                MemoryMarshal.Write(output[(3 * x + 16)..], rgb.GetUpper().AsUInt64().ToScalar());
            }
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> PackRgb(Vector256<byte> input, Vector256<byte> shuffle,
        Vector256<int> order) =>
        Avx2.PermuteVar8x32(Avx2.Shuffle(input, shuffle).AsInt32(), order).AsByte();

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ConvertRgbToGray(in ImageView source, Span<byte> destination, int stride,
        CancellationToken cancellationToken)
    {
        // Center input bytes at zero to use an unsigned coefficient of 150 with PMADDUBSW.
        // Both pair sums and the full weighted sum fit in an Int16 (-32768..32512).
        var weights = Vector128.Create(source.Format == ImagePixelFormat.Rgb24
            ? 0x001d964du : 0x004d961du).AsByte();
        var low = Vector128.Create((byte)0, 1, 2, 128, 3, 4, 5, 128, 6, 7, 8, 128, 9, 10, 11, 128);
        var high = low + Vector128.Create((byte)4);
        var bias = Vector128.Create((byte)128);
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var row = source.Pixels.Slice(y * source.StrideBytes, source.Width * 3);
            var output = destination.Slice(y * stride, source.Width);
            for (int block = 0; block < source.Width; block += 8)
            {
                int x = Math.Min(block, source.Width - 8);
                var first = MemoryMarshal.Read<Vector128<byte>>(row[(3 * x)..]);
                var second = MemoryMarshal.Read<Vector128<byte>>(row[(3 * x + 8)..]);
                var a = Ssse3.MultiplyAddAdjacent(weights, (Ssse3.Shuffle(first, low) ^ bias).AsSByte());
                var b = Ssse3.MultiplyAddAdjacent(weights, (Ssse3.Shuffle(second, high) ^ bias).AsSByte());
                var sum = Ssse3.HorizontalAdd(a, b).AsUInt16();
                var gray = (sum + Vector128.Create((ushort)0x8080)) >>> 8;
                var bytes = Sse2.PackUnsignedSaturate(gray.AsInt16(), Vector128<short>.Zero);
                MemoryMarshal.Write(output[x..], bytes.AsUInt64().ToScalar());
            }
        }
    }

    internal static bool IsRowOpaque(ReadOnlySpan<byte> row, byte alphaOffset)
    {
        int offset = 0;
        if (Avx2.IsSupported && row.Length >= 32)
        {
            Vector256<byte> alphaMask = alphaOffset == 0
                ? LeadingAlphaMask
                : TrailingAlphaMask;
            ref byte start = ref MemoryMarshal.GetReference(row);
            for (; offset <= row.Length - 128; offset += 128)
            {
                nuint index = (nuint)offset;
                var first = Vector256.LoadUnsafe(ref start, index) & Vector256.LoadUnsafe(ref start, index + 32);
                var second = Vector256.LoadUnsafe(ref start, index + 64) & Vector256.LoadUnsafe(ref start, index + 96);
                if ((first & second & alphaMask) != alphaMask)
                    return false;
            }
            int completeBytes = row.Length & ~31;
            for (; offset < completeBytes; offset += 32)
            {
                Vector256<byte> pixels = MemoryMarshal.Read<Vector256<byte>>(row.Slice(offset));
                if (Avx2.MoveMask(Avx2.CompareEqual(Avx2.And(pixels, alphaMask), alphaMask)) != -1)
                    return false;
            }
        }

        offset += alphaOffset;
        for (; offset < row.Length; offset += 4)
        {
            if (row[offset] != 255)
                return false;
        }
        return true;
    }

    private static bool TryConvertOpaqueToGray(in ImageView source, Span<byte> destination,
        int destinationStride, ImagePixelFormat destinationFormat,
        CancellationToken cancellationToken)
    {
        if (!IsFourChannel(source.Format) || destinationFormat != ImagePixelFormat.Gray8 ||
            source.Width < 4 || !Sse2.IsSupported || !Ssse3.IsSupported)
            return false;

        Span<int> sourceChannels = stackalloc int[4];
        ChannelOffsets(source.Format, sourceChannels);
        Span<byte> redMaskBytes = stackalloc byte[16];
        Span<byte> greenMaskBytes = stackalloc byte[16];
        Span<byte> blueMaskBytes = stackalloc byte[16];
        redMaskBytes.Fill(0xff);
        greenMaskBytes.Fill(0xff);
        blueMaskBytes.Fill(0xff);
        for (int pixel = 0; pixel < 4; pixel++)
        {
            redMaskBytes[pixel] = (byte)(pixel * 4 + sourceChannels[0]);
            greenMaskBytes[pixel] = (byte)(pixel * 4 + sourceChannels[1]);
            blueMaskBytes[pixel] = (byte)(pixel * 4 + sourceChannels[2]);
        }

        Vector128<byte> redMask = Vector128.Create(redMaskBytes);
        Vector128<byte> greenMask = Vector128.Create(greenMaskBytes);
        Vector128<byte> blueMask = Vector128.Create(blueMaskBytes);
        Vector128<ushort> redWeight = Vector128.Create((ushort)77);
        Vector128<ushort> greenWeight = Vector128.Create((ushort)150);
        Vector128<ushort> blueWeight = Vector128.Create((ushort)29);
        Vector128<ushort> rounding = Vector128.Create((ushort)128);
        Vector128<byte> zero = Vector128<byte>.Zero;
        byte alphaOffset = (byte)sourceChannels[3];
        int simdPixels = source.Width / 4 * 4;
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> inputRow = source.Pixels.Slice(y * source.StrideBytes,
                source.Width * 4);
            if (!IsRowOpaque(inputRow, alphaOffset))
                return false;

            Span<byte> outputRow = destination.Slice(y * destinationStride, source.Width);
            for (int pixel = 0; pixel < simdPixels; pixel += 4)
            {
                Vector128<byte> input = MemoryMarshal.Read<Vector128<byte>>(
                    inputRow.Slice(pixel * 4));
                Vector128<ushort> red = Sse2.UnpackLow(Ssse3.Shuffle(input, redMask), zero)
                    .AsUInt16();
                Vector128<ushort> green = Sse2.UnpackLow(Ssse3.Shuffle(input, greenMask), zero)
                    .AsUInt16();
                Vector128<ushort> blue = Sse2.UnpackLow(Ssse3.Shuffle(input, blueMask), zero)
                    .AsUInt16();
                Vector128<ushort> gray = Sse2.Add(
                    Sse2.Add(Sse2.MultiplyLow(red, redWeight),
                        Sse2.MultiplyLow(green, greenWeight)),
                    Sse2.Add(Sse2.MultiplyLow(blue, blueWeight), rounding));
                Vector128<byte> packed = Sse2.PackUnsignedSaturate(
                    Sse2.ShiftRightLogical(gray, 8).AsInt16(), Vector128<short>.Zero).AsByte();
                MemoryMarshal.Write(outputRow.Slice(pixel), packed.AsUInt32().ToScalar());
            }

            ConvertRow(inputRow.Slice(simdPixels * 4), outputRow.Slice(simdPixels),
                source.Width - simdPixels, source.Format, destinationFormat, default);
        }
        return true;
    }

    private static void ReadPixel(ReadOnlySpan<byte> pixel, ImagePixelFormat format,
        out byte red, out byte green, out byte blue, out byte alpha)
    {
        if (format == ImagePixelFormat.Gray8)
        {
            red = green = blue = pixel[0];
            alpha = 255;
            return;
        }

        switch (format)
        {
            case ImagePixelFormat.Rgb24:
                red = pixel[0]; green = pixel[1]; blue = pixel[2]; alpha = 255; return;
            case ImagePixelFormat.Bgr24:
                blue = pixel[0]; green = pixel[1]; red = pixel[2]; alpha = 255; return;
            case ImagePixelFormat.Rgba32:
                red = pixel[0]; green = pixel[1]; blue = pixel[2]; alpha = pixel[3]; return;
            case ImagePixelFormat.Bgra32:
                blue = pixel[0]; green = pixel[1]; red = pixel[2]; alpha = pixel[3]; return;
            case ImagePixelFormat.Argb32:
                alpha = pixel[0]; red = pixel[1]; green = pixel[2]; blue = pixel[3]; return;
            case ImagePixelFormat.Abgr32:
                alpha = pixel[0]; blue = pixel[1]; green = pixel[2]; red = pixel[3]; return;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }

    private static void WriteRgb(Span<byte> pixel, ImagePixelFormat format, byte red, byte green,
        byte blue, byte alpha)
    {
        switch (format)
        {
            case ImagePixelFormat.Rgb24:
                pixel[0] = red; pixel[1] = green; pixel[2] = blue; return;
            case ImagePixelFormat.Bgr24:
                pixel[0] = blue; pixel[1] = green; pixel[2] = red; return;
            case ImagePixelFormat.Rgba32:
                pixel[0] = red; pixel[1] = green; pixel[2] = blue; pixel[3] = alpha; return;
            case ImagePixelFormat.Bgra32:
                pixel[0] = blue; pixel[1] = green; pixel[2] = red; pixel[3] = alpha; return;
            case ImagePixelFormat.Argb32:
                pixel[0] = alpha; pixel[1] = red; pixel[2] = green; pixel[3] = blue; return;
            case ImagePixelFormat.Abgr32:
                pixel[0] = alpha; pixel[1] = blue; pixel[2] = green; pixel[3] = red; return;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }

    internal static byte Composite(byte color, byte background, byte alpha) =>
        (byte)((color * alpha + background * (255 - alpha) + 127) / 255);

    private static bool IsFourChannel(ImagePixelFormat format) => format is
        ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
        ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32;

    private static void ChannelOffsets(ImagePixelFormat format, Span<int> offsets)
    {
        switch (format)
        {
            case ImagePixelFormat.Rgba32:
                offsets[0] = 0; offsets[1] = 1; offsets[2] = 2; offsets[3] = 3; return;
            case ImagePixelFormat.Bgra32:
                offsets[0] = 2; offsets[1] = 1; offsets[2] = 0; offsets[3] = 3; return;
            case ImagePixelFormat.Argb32:
                offsets[0] = 1; offsets[1] = 2; offsets[2] = 3; offsets[3] = 0; return;
            case ImagePixelFormat.Abgr32:
                offsets[0] = 3; offsets[1] = 2; offsets[2] = 1; offsets[3] = 0; return;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }

    private static void ChannelOrder(ImagePixelFormat format, Span<byte> channels)
    {
        Span<int> values = stackalloc int[4];
        ChannelOffsets(format, values);
        for (int offset = 0; offset < 4; offset++)
            for (int channel = 0; channel < 4; channel++)
                if (values[channel] == offset)
                {
                    channels[offset] = (byte)channel;
                    break;
                }
    }
}
