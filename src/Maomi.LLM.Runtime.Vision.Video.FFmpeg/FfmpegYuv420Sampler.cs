using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

// An exact 3:1 bilinear reduction uses only (3x+1, 3y+1). Unscaled
// libswscale RGB24 shares one chroma pair for each 2x2 luma block.
internal static unsafe class FfmpegYuv420Sampler
{
    internal static bool Supports(AvFrame* frame, in YoloVideoGeometry original,
        in YoloVideoGeometry requested)
    {
        if (!Avx2.IsSupported || original.RotationDegrees != 0 ||
            frame->Width != original.EncodedWidth || frame->Height != original.EncodedHeight ||
            original.EncodedWidth != original.DecodedWidth ||
            original.EncodedHeight != original.DecodedHeight ||
            requested.DecodedWidth * 3 != original.DecodedWidth ||
            requested.DecodedHeight * 3 != original.DecodedHeight ||
            requested.StrideBytes != requested.DecodedWidth * 3 ||
            requested.DecodedWidth % 16 != 0 || requested.DecodedHeight % 2 != 0 ||
            frame->Format is not ((int)AvPixelFormat.Yuv420P or (int)AvPixelFormat.YuvJ420P))
            return false;

        var data = (byte**)frame;
        var stride = (int*)frame->LineSize;
        return data[0] != null && data[1] != null && data[2] != null &&
            stride[0] >= frame->Width && stride[1] >= frame->Width / 2 && stride[2] >= frame->Width / 2;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Convert(AvFrame* frame, Span<byte> destination)
    {
        // Match FFmpeg 7.1.1 libswscale's unscaled x86 RGB24 conversion.
        // sws_getContext takes the pixel format, not AVFrame colour metadata.
        // Each Q13 product is floored separately before adding and clipping.
        bool fullRange = frame->Format == (int)AvPixelFormat.YuvJ420P;
        var yOffset = Vector256.Create((short)(fullRange ? 0 : 16));
        var yScale = Vector256.Create((short)(fullRange ? 8192 : 9539));
        var redV = Vector256.Create((short)(fullRange ? 11485 : 13075));
        var greenU = Vector256.Create((short)(fullRange ? -2819 : -3209));
        var greenV = Vector256.Create((short)(fullRange ? -5850 : -6660));
        var blueU = Vector256.Create((short)(fullRange ? 14516 : 16525));

        int rowBytes = frame->Width;
        int height = frame->Height / 3;
        var data = (byte**)frame;
        var stride = (int*)frame->LineSize;
        for (int row = 0; row < height; row++)
        {
            int sourceY = row * 3 + 1;
            byte* y = data[0] + (nint)sourceY * stride[0];
            byte* u = data[1] + (nint)(sourceY / 2) * stride[1];
            byte* v = data[2] + (nint)(sourceY / 2) * stride[2];
            Span<byte> output = destination.Slice(row * rowBytes, rowBytes);
            for (int x = 0; x < rowBytes; x += 48)
            {
                var luma = (Avx2.ConvertToVector256Int16(SampleY(y + x)) - yOffset) << 3;
                var cb = SampleChroma(u + x / 2);
                var cr = SampleChroma(v + x / 2);
                var gray = Avx2.MultiplyHigh(luma, yScale);
                var red = gray + Avx2.MultiplyHigh(cr, redV);
                var green = gray + Avx2.MultiplyHigh(cb, greenU) + Avx2.MultiplyHigh(cr, greenV);
                var blue = gray + Avx2.MultiplyHigh(cb, blueU);
                StoreRgb(output[x..], Clip(red), Clip(green), Clip(blue));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> SampleY(byte* source)
    {
        const byte skip = 128;
        var first = Vector128.Create((byte)1, 4, 7, 10, 13, skip, skip, skip,
            skip, skip, skip, skip, skip, skip, skip, skip);
        var middle = Vector128.Create(skip, skip, skip, skip, skip, 0, 3, 6, 9, 12, 15,
            skip, skip, skip, skip, skip);
        var last = Vector128.Create(skip, skip, skip, skip, skip, skip, skip, skip,
            skip, skip, skip, 2, 5, 8, 11, 14);
        return Ssse3.Shuffle(Vector128.Load(source), first)
            | Ssse3.Shuffle(Vector128.Load(source + 16), middle)
            | Ssse3.Shuffle(Vector128.Load(source + 32), last);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> SampleChroma(byte* source)
    {
        var first = Vector128.Create((byte)0, 2, 3, 5, 6, 8, 9, 11, 0, 0, 0, 0, 0, 0, 0, 0);
        var low = Ssse3.Shuffle(Vector128.Load(source), first);
        var high = Ssse3.Shuffle(Vector128.Load(source + 8), first + Vector128.Create((byte)4));
        var values = Sse2.UnpackLow(low.AsUInt64(), high.AsUInt64()).AsByte();
        return (Avx2.ConvertToVector256Int16(values) - Vector256.Create((short)128)) << 3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> Clip(Vector256<short> values) =>
        Sse2.PackUnsignedSaturate(values.GetLower(), values.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreRgb(Span<byte> output, Vector128<byte> red, Vector128<byte> green,
        Vector128<byte> blue)
    {
        // Each 16-byte segment begins with a different channel of the RGB triplet.
        const byte skip = 128;
        var a = Vector128.Create((byte)0, skip, skip, 1, skip, skip, 2, skip,
            skip, 3, skip, skip, 4, skip, skip, 5);
        var b = Vector128.Create(skip, 0, skip, skip, 1, skip, skip, 2,
            skip, skip, 3, skip, skip, 4, skip, skip);
        var c = Vector128.Create(skip, skip, 0, skip, skip, 1, skip, skip,
            2, skip, skip, 3, skip, skip, 4, skip);
        var five = Vector128.Create((byte)5);
        var six = Vector128.Create((byte)6);
        (Ssse3.Shuffle(red, a) | Ssse3.Shuffle(green, b) | Ssse3.Shuffle(blue, c)).CopyTo(output);
        (Ssse3.Shuffle(green, a + five) | Ssse3.Shuffle(blue, b + five)
            | Ssse3.Shuffle(red, c + six)).CopyTo(output[16..]);
        (Ssse3.Shuffle(blue, a + five + five) | Ssse3.Shuffle(red, b + five + six)
            | Ssse3.Shuffle(green, c + five + six)).CopyTo(output[32..]);
    }
}
