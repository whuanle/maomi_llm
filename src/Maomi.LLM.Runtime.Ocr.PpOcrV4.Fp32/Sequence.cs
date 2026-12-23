using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

// Nodes 238 and 353. The sequence length is exactly five vectors.
// Keep the original input-channel and left/center/right tap order.
internal static class Sequence
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> output, CancellationToken ct)
    {
        int channels = input.Length / 40;
        if (channels is not (480 or 960) || input.Length != channels * 40 || bias.Length != 60 ||
            weights.Length != channels * 180 || output.Length != 2400 || input.Overlaps(output))
            throw new ArgumentException("Unexpected sequence convolution geometry.");
        ref float source = ref MemoryMarshal.GetReference(input);
        ref float filter = ref MemoryMarshal.GetReference(weights);
        for (int o = 0; o < 60; o += 2)
        {
            var a0 = Vector256.Create(bias[o]);
            var b0 = Vector256.Create(bias[o + 1]);
            var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0;
            var b1 = b0; var b2 = b0; var b3 = b0; var b4 = b0;
            ref float wa = ref Unsafe.Add(ref filter, o * channels * 3);
            ref float wb = ref Unsafe.Add(ref wa, channels * 3);
            for (int c = 0; c < channels; c++)
            {
                if ((c & 127) == 0) ct.ThrowIfCancellationRequested();
                ref float x = ref Unsafe.Add(ref source, c * 40);
                var first = Vector256.LoadUnsafe(ref x);
                var last = Vector256.LoadUnsafe(ref x, 32);
                var u = Vector256.Create(Unsafe.Add(ref wa, c * 3));
                var v = Vector256.Create(Unsafe.Add(ref wb, c * 3));
                var s = Avx2.PermuteVar8x32(first, Vector256.Create(0,0,1,2,3,4,5,6));
                a0 = Avx.Blend(Fma.MultiplyAdd(s, u, a0), a0, 1);
                b0 = Avx.Blend(Fma.MultiplyAdd(s, v, b0), b0, 1);
                s = Vector256.LoadUnsafe(ref x, 7);
                a1 = Fma.MultiplyAdd(s, u, a1);
                b1 = Fma.MultiplyAdd(s, v, b1);
                s = Vector256.LoadUnsafe(ref x, 15);
                a2 = Fma.MultiplyAdd(s, u, a2);
                b2 = Fma.MultiplyAdd(s, v, b2);
                s = Vector256.LoadUnsafe(ref x, 23);
                a3 = Fma.MultiplyAdd(s, u, a3);
                b3 = Fma.MultiplyAdd(s, v, b3);
                s = Vector256.LoadUnsafe(ref x, 31);
                a4 = Fma.MultiplyAdd(s, u, a4);
                b4 = Fma.MultiplyAdd(s, v, b4);
                u = Vector256.Create(Unsafe.Add(ref wa, c * 3 + 1));
                v = Vector256.Create(Unsafe.Add(ref wb, c * 3 + 1));
                s = first;
                a0 = Fma.MultiplyAdd(s, u, a0);
                b0 = Fma.MultiplyAdd(s, v, b0);
                s = Vector256.LoadUnsafe(ref x, 8);
                a1 = Fma.MultiplyAdd(s, u, a1);
                b1 = Fma.MultiplyAdd(s, v, b1);
                s = Vector256.LoadUnsafe(ref x, 16);
                a2 = Fma.MultiplyAdd(s, u, a2);
                b2 = Fma.MultiplyAdd(s, v, b2);
                s = Vector256.LoadUnsafe(ref x, 24);
                a3 = Fma.MultiplyAdd(s, u, a3);
                b3 = Fma.MultiplyAdd(s, v, b3);
                s = last;
                a4 = Fma.MultiplyAdd(s, u, a4);
                b4 = Fma.MultiplyAdd(s, v, b4);
                u = Vector256.Create(Unsafe.Add(ref wa, c * 3 + 2));
                v = Vector256.Create(Unsafe.Add(ref wb, c * 3 + 2));
                s = Vector256.LoadUnsafe(ref x, 1);
                a0 = Fma.MultiplyAdd(s, u, a0);
                b0 = Fma.MultiplyAdd(s, v, b0);
                s = Vector256.LoadUnsafe(ref x, 9);
                a1 = Fma.MultiplyAdd(s, u, a1);
                b1 = Fma.MultiplyAdd(s, v, b1);
                s = Vector256.LoadUnsafe(ref x, 17);
                a2 = Fma.MultiplyAdd(s, u, a2);
                b2 = Fma.MultiplyAdd(s, v, b2);
                s = Vector256.LoadUnsafe(ref x, 25);
                a3 = Fma.MultiplyAdd(s, u, a3);
                b3 = Fma.MultiplyAdd(s, v, b3);
                s = Avx2.PermuteVar8x32(last, Vector256.Create(1,2,3,4,5,6,7,7));
                a4 = Avx.Blend(Fma.MultiplyAdd(s, u, a4), a4, 128);
                b4 = Avx.Blend(Fma.MultiplyAdd(s, v, b4), b4, 128);
            }
            var pair = output.Slice(o * 40, 80);
            a0.CopyTo(pair[0..]);
            a1.CopyTo(pair[8..]);
            a2.CopyTo(pair[16..]);
            a3.CopyTo(pair[24..]);
            a4.CopyTo(pair[32..]);
            b0.CopyTo(pair[40..]);
            b1.CopyTo(pair[48..]);
            b2.CopyTo(pair[56..]);
            b3.CopyTo(pair[64..]);
            b4.CopyTo(pair[72..]);
        }
    }
}
