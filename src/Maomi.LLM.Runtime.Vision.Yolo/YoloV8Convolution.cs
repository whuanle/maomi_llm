using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static Maomi.LLM.Runtime.Models.Vision.Yolo.YoloV8Plan;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed partial class YoloV8Convolution
{
    private readonly Memory<float> _weights;
    private readonly float[] _bias;
    private readonly int _kernel;
    private readonly int _stride;
    private readonly bool _activate;

    internal bool UsesAvx512 { get; }
    internal int PackedBytes => (_weights.Length + _bias.Length) * sizeof(float);

    internal YoloV8Convolution(Map source, Map target, int kernel, int stride, bool activate, bool winograd,
        bool allowAvx512, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)
    {
        int depth = source.Channels * kernel * kernel;
        if (weights.Length != depth * target.Channels || bias.Length != target.Channels ||
            target.Channels % 16 != 0 || target.Size < 6 || source.Size != target.Size * stride ||
            kernel is not (1 or 3) || stride is not (1 or 2))
            throw new InvalidDataException("Unexpected YOLOv8 convolution geometry.");
        _bias = bias.ToArray();
        _kernel = kernel;
        _stride = stride;
        _activate = activate;
        UsesAvx512 = allowAvx512 && Avx512F.IsSupported;
        if (winograd && kernel == 3 && stride == 1 && source.Channels >= 32)
        {
            _weights = TransformWeights(weights, source.Channels, target.Channels);
            // Four workers divide the smallest map evenly when each row pair
            // is split into two independent ten-pixel strips with private scratch.
            WinogradUnits = target.Size == 20 && WinogradTiles == 5 ? 20 : target.Size / 2;
            ScratchElements = WinogradUnits * ScratchPerRow(source.Channels);
            return;
        }
        _weights = AllocateAligned(weights.Length);
        Span<float> panels = _weights.Span;

        // OIHW -> [output block, kernel row, kernel column, input channel, 16].
        // All three kernels consume the same panels, including the 10-pixel AVX-512 tile.
        int packed = 0;
        for (int block = 0; block < target.Channels; block += 16)
        for (int tap = 0; tap < kernel * kernel; tap++)
        for (int input = 0; input < source.Channels; input++)
        for (int lane = 0; lane < 16; lane++)
            panels[packed++] = weights[(block + lane) * depth + input * kernel * kernel + tap];
    }

    // A 16-lane panel fits in one cache line. Pin shared weights for stable
    // alignment. Session scratch can move during LOH compaction, so all kernels
    // support unaligned accesses even though the initial layout is aligned.
    internal static unsafe Memory<float> AllocateAligned(int length, bool pinned = true)
    {
        float[] storage = GC.AllocateUninitializedArray<float>(length + 15, pinned);
        fixed (float* p = storage)
        {
            int offset = (int)((64 - ((nuint)p & 63)) & 63) / sizeof(float);
            return storage.AsMemory(offset, length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(Span<float> workspace, Step step, int first, int last)
    {
        if (ScratchElements != 0)
        {
            Winograd(workspace, step, first, last);
            return;
        }
        Map source = step.Source;
        Map target = step.Target;
        Map? residual = step.Extra;
        int pad = _kernel / 2;
        int width = target.Size;
        // Five positions exactly partition every AVX2 row, including the 20px head.
        int pixels = Avx2.IsSupported && Fma.IsSupported ? 5 : 6;
        if (Avx512F.IsSupported && UsesAvx512 && width % 10 == 0) pixels = 10;
        int blockLength = _kernel * _kernel * source.Channels;
        int inputStep = source.Pixel * _stride;
        int outputStep = target.Pixel;
        fixed (float* arena = workspace, weights = _weights.Span, bias = _bias)
        {
            float* input = arena + source.Start - pad * (source.Row + source.Pixel);
            for (int y = first; y < last; y++)
            {
                float* row = input + y * source.Row * _stride;
                float* output = arena + target.Start + y * target.Row;
                // Letterboxing repeats complete rows. Compare every source bit,
                // including padded taps, and reuse only this worker's own result.
                float* skip = residual is null ? null : arena + residual.Start + y * residual.Row;
                if (y > first && width >= 80 &&
                    SameWindow(row, source, source.Size + 2 * pad, _kernel, _stride) &&
                    (residual is null || SameWindow(skip, residual, width, 1, 1)))
                {
                    CopyRow(output, target, 1);
                    continue;
                }
                for (int c = 0; c < target.Channels;)
                {
                    float* panel = weights + c * blockLength;
                    // Pair complete, contiguous reductions. A sliced 3x3 filter
                    // needs the single-panel kernel's per-tap input addressing.
                    int pairStride = Avx512F.IsSupported && pixels == 10 && c + 32 <= target.Channels &&
                        (_kernel == 1 || (source.Pixel == source.Channels && blockLength >= 128))
                        ? blockLength * 16 : 0;
                    for (int x = 0; x < width; x += pixels)
                    {
                        // A short tail recomputes the last full tile within this same row.
                        // The residual is immutable and no other worker owns this row.
                        int start = Math.Min(x, width - pixels);
                        float* tile = row + start * inputStep;
                        float* result = output + start * outputStep + c;
                        if (source.Pixel == source.Channels && blockLength >= 128 &&
                            (_kernel == 3 || blockLength % 32 == 0))
                        {
                            // Bound the FP32 partial reduction length for deep layers.
                            // Every eligible source has contiguous channels at each tap.
                            int rowLength = _kernel * source.Channels;
                            int chunk = _kernel == 3 ? rowLength : 32;
                            if (!Avx2.IsSupported || !Fma.IsSupported)
                                chunk = _kernel == 3 ? 64 : 128;
                            for (int ky = 0; ky < _kernel; ky++)
                            for (int k = 0; k < rowLength; k += chunk)
                            {
                                int depth = Math.Min(chunk, rowLength - k);
                                int weightOffset = ky * rowLength + k;
                                Tile(tile + ky * source.Row + k, inputStep, 0, depth, depth,
                                    panel + weightOffset * 16, weightOffset == 0 ? bias + c : null,
                                    result, outputStep, 1, pixels, pairStride);
                            }
                        }
                        else
                            Tile(tile, inputStep, source.Row, source.Pixel, source.Channels,
                                panel, bias + c, result, outputStep, _kernel, pixels, pairStride);
                    }
                    c += pairStride == 0 ? 16 : 32;
                }
                if (_activate)
                    Activate(output, skip, width, outputStep, target.Channels);
            }
        }
    }

    // C2f branches read and write disjoint slices of the same NHWC pixel.
    // Compare only initialized input lanes and preserve the sibling outputs.
    private static unsafe bool SameWindow(float* row, Map source, int width, int height, int stride)
    {
        int distance = source.Row * stride;
        if (source.Pixel == source.Channels && (height == 1 || width == source.Size + 2))
            return SameRows(row, distance, (height - 1) * source.Row + width * source.Pixel);
        for (int y = 0; y < height; y++, row += source.Row)
        for (int x = 0; x < width; x++)
            if (!SameRows(row + x * source.Pixel, distance, source.Channels))
                return false;
        return true;
    }

    private static unsafe void CopyRow(float* output, Map target, int stride)
    {
        int channels = target.Channels;
        int width = target.Size;
        if (target.Pixel == channels)
        {
            channels *= width;
            width = 1;
        }
        for (int x = 0; x < width; x++, output += target.Pixel)
            new ReadOnlySpan<float>(output - stride * target.Row, channels).CopyTo(new Span<float>(output, channels));
    }

    private static unsafe bool SameRows(float* current, int distance, int length) =>
        new ReadOnlySpan<int>(current, length).SequenceEqual(new ReadOnlySpan<int>(current - distance, length));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Tile(float* input, int step, int row, int pixel, int channels,
        float* weights, float* bias, float* output, int stride, int kernel, int pixels, int pairStride)
    {
        if (Avx512F.IsSupported && pixels == 10)
        {
            if (pairStride != 0)
                DirectPair512(input, step, channels, weights, weights + pairStride, bias, output, stride);
            else
                Direct512(input, step, row, pixel, channels, weights, bias, output, stride, kernel);
            return;
        }
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            Tile128(input, step, row, pixel, channels, weights, bias == null ? output : bias,
                bias == null ? stride : 0, output, stride, kernel);
            return;
        }
        var a0 = Vector256<float>.Zero;
        var a1 = Vector256<float>.Zero;
        var b0 = a0;
        var b1 = a1;
        var c0 = a0;
        var c1 = a1;
        var d0 = a0;
        var d1 = a1;
        var e0 = a0;
        var e1 = a1;
        int columns = pixel == channels ? 1 : kernel;
        int inner = pixel == channels ? kernel * channels : channels;
        for (int y = 0; y < kernel; y++)
        for (int x = 0; x < columns; x++)
        {
            float* a = input + y * row + x * pixel;
            float* b = a + step;
            float* c = b + step;
            float* d = c + step;
            float* e = d + step;
            for (nint i = 0; i < inner; i++, weights += 16)
            {
                var lo = Avx.LoadVector256(weights);
                var hi = Avx.LoadVector256(weights + 8);
                var v = Avx.BroadcastScalarToVector256(a + i);
                a0 = Fma.MultiplyAdd(lo, v, a0);
                a1 = Fma.MultiplyAdd(hi, v, a1);
                v = Avx.BroadcastScalarToVector256(b + i);
                b0 = Fma.MultiplyAdd(lo, v, b0);
                b1 = Fma.MultiplyAdd(hi, v, b1);
                v = Avx.BroadcastScalarToVector256(c + i);
                c0 = Fma.MultiplyAdd(lo, v, c0);
                c1 = Fma.MultiplyAdd(hi, v, c1);
                v = Avx.BroadcastScalarToVector256(d + i);
                d0 = Fma.MultiplyAdd(lo, v, d0);
                d1 = Fma.MultiplyAdd(hi, v, d1);
                v = Avx.BroadcastScalarToVector256(e + i);
                e0 = Fma.MultiplyAdd(lo, v, e0);
                e1 = Fma.MultiplyAdd(hi, v, e1);
            }
        }
        if (bias == null)
        {
            Avx.Store(output, a0 + Avx.LoadVector256(output));
            Avx.Store(output + 8, a1 + Avx.LoadVector256(output + 8));
            Avx.Store(output + stride, b0 + Avx.LoadVector256(output + stride));
            Avx.Store(output + stride + 8, b1 + Avx.LoadVector256(output + stride + 8));
            Avx.Store(output + 2 * stride, c0 + Avx.LoadVector256(output + 2 * stride));
            Avx.Store(output + 2 * stride + 8, c1 + Avx.LoadVector256(output + 2 * stride + 8));
            output += 3 * stride;
            Avx.Store(output, d0 + Avx.LoadVector256(output));
            Avx.Store(output + 8, d1 + Avx.LoadVector256(output + 8));
            Avx.Store(output + stride, e0 + Avx.LoadVector256(output + stride));
            Avx.Store(output + stride + 8, e1 + Avx.LoadVector256(output + stride + 8));
            return;
        }
        var biasLo = Avx.LoadVector256(bias);
        var biasHi = Avx.LoadVector256(bias + 8);
        Avx.Store(output, a0 + biasLo);
        Avx.Store(output + 8, a1 + biasHi);
        Avx.Store(output + stride, b0 + biasLo);
        Avx.Store(output + stride + 8, b1 + biasHi);
        Avx.Store(output + 2 * stride, c0 + biasLo);
        Avx.Store(output + 2 * stride + 8, c1 + biasHi);
        output += 3 * stride;
        Avx.Store(output, d0 + biasLo);
        Avx.Store(output + 8, d1 + biasHi);
        Avx.Store(output + stride, e0 + biasLo);
        Avx.Store(output + stride + 8, e1 + biasHi);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Activate(float* output, float* skip, int width, int stride, int channels)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            Activate128(output, skip, width, stride, channels);
            return;
        }
        // A full row is contiguous. Sliced C2f maps keep their per-pixel stride.
        if (channels == stride)
        {
            channels *= width;
            width = 1;
        }
        if (Avx512F.IsSupported && UsesAvx512)
        {
            Activate512(output, skip, width, stride, channels);
            return;
        }
        for (int i = 0; i < width; i++, output += stride)
        {
            for (nint c = 0; c < channels; c += 16)
            {
                var a = Avx.LoadVector256(output + c);
                var b = Avx.LoadVector256(output + c + 8);
                // Share the range check, retaining per-vector fallback on extreme inputs.
                var extremeA = Avx.CompareGreaterThan(Vector256.Abs(a), Vector256.Create(87f));
                var extremeB = Avx.CompareGreaterThan(Vector256.Abs(b), Vector256.Create(87f));
                if (Avx.MoveMask(extremeA | extremeB) != 0)
                {
                    ActivateExtreme(output + c, skip == null ? null : skip + c);
                    continue;
                }
                a *= Vector256<float>.One / (Vector256<float>.One + ExpNormal(-a));
                b *= Vector256<float>.One / (Vector256<float>.One + ExpNormal(-b));
                if (skip != null)
                {
                    a += Avx.LoadVector256(skip + c);
                    b += Avx.LoadVector256(skip + c + 8);
                }
                Avx.Store(output + c, a);
                Avx.Store(output + c + 8, b);
            }
            if (skip != null) skip += stride;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void ActivateExtreme(float* output, float* skip)
    {
        // Pass only pointers across the cold call so the hot path need not spill either vector.
        for (int i = 0; i < 16; i += 8)
        {
            var value = Avx.LoadVector256(output + i);
            value *= Sigmoid(value);
            if (skip != null) value += Avx.LoadVector256(skip + i);
            Avx.Store(output + i, value);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Sigmoid(Vector256<float> x) =>
        Vector256<float>.One / (Vector256<float>.One + Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Exp(Vector256<float> x)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
            return Vector256.Create(Exp128(x.GetLower()), Exp128(x.GetUpper()));
        // x = n*log(2) + r, |r| <= log(2)/2. The degree-seven Taylor
        // remainder on this interval is below 8e-9. Keep the rounded power
        // of two in the normal FP32 range, including extreme trained logits.
        if (Avx.MoveMask(Avx.CompareGreaterThan(Vector256.Abs(x), Vector256.Create(87f))) != 0)
            return ExpSlow(x);
        return ExpNormal(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpNormal(Vector256<float> x)
    {
        var n = Avx.RoundToNearestInteger(x * Vector256.Create(1.4426950408889634f));
        var r = Fma.MultiplyAdd(n, Vector256.Create(-0.693145751953125f), x);
        r = Fma.MultiplyAdd(n, Vector256.Create(-1.428606765330187e-6f), r);
        var p = Fma.MultiplyAdd(r, Vector256.Create(1f / 5040), Vector256.Create(1f / 720));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 120));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 24));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 6));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(0.5f));
        p = Fma.MultiplyAdd(r, p, Vector256<float>.One);
        p = Fma.MultiplyAdd(r, p, Vector256<float>.One);
        var exponent = Avx.ConvertToVector256Int32WithTruncation(n) + Vector256.Create(127);
        return p * Avx2.ShiftLeftLogical(exponent, 23).AsSingle();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector256<float> ExpSlow(Vector256<float> x) =>
        Vector256.Create(MathF.Exp(x[0]), MathF.Exp(x[1]), MathF.Exp(x[2]), MathF.Exp(x[3]),
            MathF.Exp(x[4]), MathF.Exp(x[5]), MathF.Exp(x[6]), MathF.Exp(x[7]));
}
