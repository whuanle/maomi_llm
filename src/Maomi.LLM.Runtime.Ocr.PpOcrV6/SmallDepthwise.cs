using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

// The Small pyramid uses a 7x7 filter per channel. Process 80 adjacent
// pixels per tap in the original accumulation order, including zero padding.
internal sealed class SmallDepthwise
{
    private readonly int _side;
    private readonly float[] _weights, _bias;

    internal SmallDepthwise(int side, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)
    {
        if (side is not (80 or 160) || weights.Length != 96 * 49 || bias.Length != 96)
            throw new ArgumentException("Expected Small pyramid weights.");
        _side = side;
        _weights = weights.ToArray();
        _bias = bias.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        int side = _side, plane = side * side, pitch = side + 6;
        if (x.Length != 96 * plane || y.Length != x.Length || start < 0 || start >= end || end > 96)
            throw new ArgumentException("Invalid channel range.");
        Span<float> buffer = stackalloc float[7 * pitch];
        buffer.Clear();
        for (int channel = start; channel < end; channel++)
        {
            var bias = Vector256.Create(_bias[channel]);
            var input = x.Slice(channel * plane, plane);
            var output = y.Slice(channel * plane, plane);
            buffer[..(3 * pitch)].Clear();
            for (int r = 0; r < 3; r++)
                input.Slice(r * side, side).CopyTo(buffer[((r + 3) * pitch + 3)..]);
            for (int r = 0; r < side; r++)
            {
                ct.ThrowIfCancellationRequested();
                var bottom = buffer.Slice((r + 6) % 7 * pitch + 3, side);
                if (r < side - 3) input.Slice((r + 3) * side, side).CopyTo(bottom);
                else bottom.Clear();
                for (int col = 0; col < side; col += 80)
                {
                    Vector256<float> s0 = bias, s1 = bias, s2 = bias, s3 = bias, s4 = bias;
                    Vector256<float> s5 = bias, s6 = bias, s7 = bias, s8 = bias, s9 = bias;
                    for (int k = 0; k < 7; k++)
                    {
                        // The last vector starts at 72 + tap and ends before the 6-pixel halo ends.
                        ref float line = ref buffer[(r + k) % 7 * pitch + col];
                        for (int tap = 0; tap < 7; tap++)
                        {
                            var w = Vector256.Create(_weights[channel * 49 + k * 7 + tap]);
                            s0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 0)), w, s0);
                            s1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 8)), w, s1);
                            s2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 16)), w, s2);
                            s3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 24)), w, s3);
                            s4 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 32)), w, s4);
                            s5 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 40)), w, s5);
                            s6 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 48)), w, s6);
                            s7 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 56)), w, s7);
                            s8 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 64)), w, s8);
                            s9 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref line, (nuint)(tap + 72)), w, s9);
                        }
                    }
                    var block = output.Slice(r * side + col, 80);
                    s0.CopyTo(block[0..]);
                    s1.CopyTo(block[8..]);
                    s2.CopyTo(block[16..]);
                    s3.CopyTo(block[24..]);
                    s4.CopyTo(block[32..]);
                    s5.CopyTo(block[40..]);
                    s6.CopyTo(block[48..]);
                    s7.CopyTo(block[56..]);
                    s8.CopyTo(block[64..]);
                    s9.CopyTo(block[72..]);
                }
            }
        }
    }
}
