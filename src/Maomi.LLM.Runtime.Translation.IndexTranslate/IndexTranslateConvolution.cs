using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal static class IndexTranslateConvolution
{
    private const int Channels = 6144;

    // Split pairs of BF16 taps into contiguous FP32 rows in the existing
    // weight tile. Each output lane then follows one channel across time.
    internal static void Unpack(ReadOnlySpan<byte> bytes, Span<float> tile, CancellationToken ct)
    {
        if (bytes.Length != Channels * 8 || tile.Length != Channels * 4)
            throw new ArgumentException("Invalid depthwise convolution weights.");
        var pairs = MemoryMarshal.Cast<byte, Vector256<float>>(bytes);
        var weights = MemoryMarshal.Cast<float, Vector256<float>>(tile);
        const int stride = Channels / 8;
        for (int i = 0; i < stride; i++)
        {
            if ((i & 63) == 0) ct.ThrowIfCancellationRequested();
            var a = pairs[i * 2];
            var b = pairs[i * 2 + 1];
            var first = Avx2.Permute4x64(Avx.Shuffle(a, b, 0x88).AsInt64(), 0xd8).AsUInt32();
            var last = Avx2.Permute4x64(Avx.Shuffle(a, b, 0xdd).AsInt64(), 0xd8).AsUInt32();
            weights[i] = Avx2.ShiftLeftLogical(first, 16).AsSingle();
            weights[i + stride] = (first & Vector256.Create(0xffff0000u)).AsSingle();
            weights[i + stride * 2] = Avx2.ShiftLeftLogical(last, 16).AsSingle();
            weights[i + stride * 3] = (last & Vector256.Create(0xffff0000u)).AsSingle();
        }
    }

    internal static void Prefill(ReadOnlySpan<float> raw, ReadOnlySpan<float> weights, Span<float> output,
        CancellationToken ct)
    {
        const int stride = Channels / 8;
        var x = MemoryMarshal.Cast<float, Vector256<float>>(raw);
        var w = MemoryMarshal.Cast<float, Vector256<float>>(weights);
        var y = MemoryMarshal.Cast<float, Vector256<float>>(output);
        // Diagnostic captures also include three right-padded rows.
        for (int r = 0; r < y.Length; r += stride)
        {
            ct.ThrowIfCancellationRequested();
            var row = y.Slice(r, stride);
            for (int c = 0; c < stride; c++)
            {
                int at = r + c;
                var a = r < 3 * stride ? default : x[at - 3 * stride];
                var b = r < 2 * stride || at >= x.Length + 2 * stride ? default : x[at - 2 * stride];
                var k = r < stride || at >= x.Length + stride ? default : x[at - stride];
                var d = at >= x.Length ? default : x[at];
                row[c] = Vector256<float>.Zero + a * w[c] + b * w[stride + c]
                    + k * w[2 * stride + c] + d * w[3 * stride + c];
            }
        }
    }

    // Each decode row has a separate request history. Shift once while
    // computing the output, retaining the original channel-major cache.
    internal static void Advance(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        Span<float> history, Span<float> output)
    {
        for (int c = 0; c < Channels; c++)
        {
            int i = c * 4;
            float a = history[i + 1], b = history[i + 2], k = history[i + 3], d = input[c];
            history[i] = a;
            history[i + 1] = b;
            history[i + 2] = k;
            history[i + 3] = d;
            output[c] = 0f + a * weights[i] + b * weights[i + 1] + k * weights[i + 2] + d * weights[i + 3];
        }
    }
}
