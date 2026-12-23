using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

// The second squeeze gate silences whole channels. Only skip channels proven
// to contain signed zeros at every retained pixel, never near-zero values.
internal sealed class GatedPoint
{
    private const int Channels = 480;
    private readonly float[] _weights, _bias;

    internal GatedPoint(ReadOnlySpan<float> weights, float[] bias)
    {
        if (weights.Length != Channels * Channels || bias.Length != Channels)
            throw new ArgumentException("Expected the 480 x 480 gated projection.");
        _bias = bias;
        _weights = new float[weights.Length];
        for (int j = 0; j < Channels; j += 16)
        for (int k = 0; k < Channels; k++)
        for (int i = 0; i < 16; i++)
        {
            float value = weights[(j + i) * Channels + k];
            if (!float.IsFinite(value)) throw new InvalidDataException("Nonfinite gated weight.");
            _weights[j * Channels + k * 16 + i] = value;
        }
    }

    private static int Select(ReadOnlySpan<float> x, Span<int> indices, CancellationToken ct)
    {
        // Integer OR retains even the least significant subnormal bit.
        Span<int> mask = stackalloc int[Channels];
        mask.Clear();
        var bits = MemoryMarshal.Cast<float, int>(x);
        ref int src = ref MemoryMarshal.GetReference(bits);
        ref int dst = ref MemoryMarshal.GetReference(mask);
        for (int row = 0; row < x.Length; row += Channels)
        {
            ct.ThrowIfCancellationRequested();
            for (int i = 0; i < Channels; i += 8)
            {
                var m = Vector256.LoadUnsafe(ref dst, (nuint)i);
                (m | Vector256.LoadUnsafe(ref src, (nuint)(row + i))).StoreUnsafe(ref dst, (nuint)i);
            }
        }
        int count = 0;
        for (int i = 0; i < Channels; i++)
            if ((mask[i] & int.MaxValue) != 0) indices[count++] = i;
        return count;
    }

    internal void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        if (x.Length is < 1 or > Channels * Channels || x.Length % (6 * Channels) != 0 ||
            y.Length != x.Length || x.Overlaps(y))
            throw new ArgumentException("Expected distinct six-pixel tiles.");
        Span<int> indices = stackalloc int[Channels];
        int count = Select(x, indices, ct);
        ref float src = ref MemoryMarshal.GetReference(x);
        ref float dst = ref MemoryMarshal.GetReference(y);
        for (int col = 0; col < Channels; col += 16)
        {
            ct.ThrowIfCancellationRequested();
            ref float weights = ref _weights[col * Channels];
            for (int row = 0; row < x.Length; row += 6 * Channels)
                Tile(ref Unsafe.Add(ref src, row), ref weights, ref _bias[col],
                    ref Unsafe.Add(ref dst, row + col), indices[..count]);
        }
        if (count != Channels) RepairZeros(x, y, ct);
    }

    // Adding a signed zero can turn -0 into +0. A different sign survives only
    // while the sum remains zero. Replay those lanes in original FMA order.
    private void RepairZeros(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        var bits = MemoryMarshal.Cast<float, int>(y);
        for (int row = 0; row < x.Length; row += Channels)
        {
            ct.ThrowIfCancellationRequested();
            var rest = bits.Slice(row, Channels);
            int col = 0;
            int index;
            while ((index = rest.IndexOf(int.MinValue)) >= 0)
            {
                col += index;
                float value = _bias[col];
                int offset = (col & ~15) * Channels + (col & 15);
                for (int k = 0; k < Channels; k++)
                    value = MathF.FusedMultiplyAdd(x[row + k], _weights[offset + k * 16], value);
                y[row + col++] = value;
                rest = rest[(index + 1)..];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile(ref float x, ref float panel, ref float bias, ref float y, ReadOnlySpan<int> indices)
    {
        var a0 = Vector256.LoadUnsafe(ref bias);
        var b0 = Vector256.LoadUnsafe(ref bias, 8);
        var a1 = a0; var b1 = b0; var a2 = a0; var b2 = b0;
        var a3 = a0; var b3 = b0; var a4 = a0; var b4 = b0;
        var a5 = a0; var b5 = b0;
        foreach (int k in indices)
        {
            ref float w = ref Unsafe.Add(ref panel, (nint)k * 16);
            ref float pixel = ref Unsafe.Add(ref x, (nint)k);
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            var v = Vector256.Create(pixel);
            a0 = Fma.MultiplyAdd(v, lo, a0);
            b0 = Fma.MultiplyAdd(v, hi, b0);
            v = Vector256.Create(Unsafe.Add(ref pixel, 1 * Channels));
            a1 = Fma.MultiplyAdd(v, lo, a1);
            b1 = Fma.MultiplyAdd(v, hi, b1);
            v = Vector256.Create(Unsafe.Add(ref pixel, 2 * Channels));
            a2 = Fma.MultiplyAdd(v, lo, a2);
            b2 = Fma.MultiplyAdd(v, hi, b2);
            v = Vector256.Create(Unsafe.Add(ref pixel, 3 * Channels));
            a3 = Fma.MultiplyAdd(v, lo, a3);
            b3 = Fma.MultiplyAdd(v, hi, b3);
            v = Vector256.Create(Unsafe.Add(ref pixel, 4 * Channels));
            a4 = Fma.MultiplyAdd(v, lo, a4);
            b4 = Fma.MultiplyAdd(v, hi, b4);
            v = Vector256.Create(Unsafe.Add(ref pixel, 5 * Channels));
            a5 = Fma.MultiplyAdd(v, lo, a5);
            b5 = Fma.MultiplyAdd(v, hi, b5);
        }
        a0.StoreUnsafe(ref y);
        b0.StoreUnsafe(ref y, 8);
        a1.StoreUnsafe(ref y, 1 * Channels);
        b1.StoreUnsafe(ref y, 1 * Channels + 8);
        a2.StoreUnsafe(ref y, 2 * Channels);
        b2.StoreUnsafe(ref y, 2 * Channels + 8);
        a3.StoreUnsafe(ref y, 3 * Channels);
        b3.StoreUnsafe(ref y, 3 * Channels + 8);
        a4.StoreUnsafe(ref y, 4 * Channels);
        b4.StoreUnsafe(ref y, 4 * Channels + 8);
        a5.StoreUnsafe(ref y, 5 * Channels);
        b5.StoreUnsafe(ref y, 5 * Channels + 8);
    }
}
