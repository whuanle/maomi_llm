using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

/// <summary>Fixed PP-OCRv4 CTC projection. One immutable weight panel serves all 40 time steps.</summary>
internal sealed class Classifier : ICtcClassifier
{
    private const int Steps = 40, Inner = 120, Classes = 6625;
    private const int Width = 24, Tail = Classes - 1;
    private readonly float[] _panels;
    private readonly float[] _bias;

    internal Classifier(ReadOnlySpan<float> weights, float[] bias, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (!Avx2.IsSupported || !Fma.IsSupported)
            throw new PlatformNotSupportedException("The PP-OCRv4 FP32 classifier requires AVX2 and FMA.");
        if (weights.Length != Inner * Classes || bias.Length != Classes)
            throw new ArgumentException("Expected 120 × 6625 CTC weights and 6625 biases.");

        // The GGUF tensor is [input, class]. Store 276 panels of [120, 24],
        // followed by the 120 values of the last class without padding.
        _bias = bias;
        _panels = new float[weights.Length];
        for (int column = 0; column < Tail; column += Width)
        {
            ct.ThrowIfCancellationRequested();
            for (int k = 0; k < Inner; k++)
                weights.Slice(k * Classes + column, Width).CopyTo(_panels.AsSpan(column * Inner + k * Width));
        }
        for (int k = 0; k < Inner; k++)
            _panels[Tail * Inner + k] = weights[k * Classes + Tail];
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Compute(ReadOnlySpan<float> x, Span<float> logits, CancellationToken ct)
    {
        if (x.Length != Steps * Inner || logits.Length != Steps * Classes ||
            x.Overlaps(logits) || logits.Overlaps(_bias))
            throw new ArgumentException("Expected distinct 40 × 120 input and 40 × 6625 output buffers.");

        ref float input = ref MemoryMarshal.GetReference(x);
        ref float weights = ref MemoryMarshal.GetArrayDataReference(_panels);
        ref float bias = ref MemoryMarshal.GetArrayDataReference(_bias);
        ref float output = ref MemoryMarshal.GetReference(logits);
        for (int column = 0; column < Tail; column += Width)
        {
            ct.ThrowIfCancellationRequested();
            ref float panel = ref Unsafe.Add(ref weights, column * Inner);
            ref float add = ref Unsafe.Add(ref bias, column);
            for (int row = 0; row < Steps; row += 4)
                Tile(ref Unsafe.Add(ref input, row * Inner), ref panel, ref add,
                    ref Unsafe.Add(ref output, row * Classes + column));
        }

        // PackedLinear.Compute processes the final one-column panel in double.
        // Add the bias in double after the last product, then round exactly once.
        for (int row = 0; row < Steps; row++)
        {
            ct.ThrowIfCancellationRequested();
            double sum = 0;
            for (int k = 0; k < Inner; k++)
                sum += (double)x[row * Inner + k] * _panels[Tail * Inner + k];
            logits[row * Classes + Tail] = (float)(sum + _bias[Tail]);
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile(ref float x, ref float panel, ref float bias, ref float dst)
    {
        // 4 rows × 3 YMM accumulators, 3 vectors of weights and one broadcast.
        // As in PackedLinear.FloatTile, start from +0, preserve the reduction
        // order in each lane, then add the bias separately in FP32.
        var a0 = Vector256<float>.Zero; var b0 = a0; var c0 = a0;
        var a1 = a0; var b1 = a0; var c1 = a0;
        var a2 = a0; var b2 = a0; var c2 = a0;
        var a3 = a0; var b3 = a0; var c3 = a0;
        for (nint k = 0; k < Inner; k++)
        {
            var a = Vector256.LoadUnsafe(ref panel);
            var b = Vector256.LoadUnsafe(ref panel, 8);
            var c = Vector256.LoadUnsafe(ref panel, 16);
            var v = Vector256.Create(Unsafe.Add(ref x, k));
            a0 = Fma.MultiplyAdd(v, a, a0);
            b0 = Fma.MultiplyAdd(v, b, b0);
            c0 = Fma.MultiplyAdd(v, c, c0);
            v = Vector256.Create(Unsafe.Add(ref x, k + Inner));
            a1 = Fma.MultiplyAdd(v, a, a1);
            b1 = Fma.MultiplyAdd(v, b, b1);
            c1 = Fma.MultiplyAdd(v, c, c1);
            v = Vector256.Create(Unsafe.Add(ref x, k + 2 * Inner));
            a2 = Fma.MultiplyAdd(v, a, a2);
            b2 = Fma.MultiplyAdd(v, b, b2);
            c2 = Fma.MultiplyAdd(v, c, c2);
            v = Vector256.Create(Unsafe.Add(ref x, k + 3 * Inner));
            a3 = Fma.MultiplyAdd(v, a, a3);
            b3 = Fma.MultiplyAdd(v, b, b3);
            c3 = Fma.MultiplyAdd(v, c, c3);
            panel = ref Unsafe.Add(ref panel, Width);
        }

        var lo = Vector256.LoadUnsafe(ref bias);
        var mid = Vector256.LoadUnsafe(ref bias, 8);
        var hi = Vector256.LoadUnsafe(ref bias, 16);
        (a0 + lo).StoreUnsafe(ref dst);
        (b0 + mid).StoreUnsafe(ref dst, 8);
        (c0 + hi).StoreUnsafe(ref dst, 16);
        (a1 + lo).StoreUnsafe(ref dst, Classes);
        (b1 + mid).StoreUnsafe(ref dst, Classes + 8);
        (c1 + hi).StoreUnsafe(ref dst, Classes + 16);
        (a2 + lo).StoreUnsafe(ref dst, 2 * Classes);
        (b2 + mid).StoreUnsafe(ref dst, 2 * Classes + 8);
        (c2 + hi).StoreUnsafe(ref dst, 2 * Classes + 16);
        (a3 + lo).StoreUnsafe(ref dst, 3 * Classes);
        (b3 + mid).StoreUnsafe(ref dst, 3 * Classes + 8);
        (c3 + hi).StoreUnsafe(ref dst, 3 * Classes + 16);
    }
}
