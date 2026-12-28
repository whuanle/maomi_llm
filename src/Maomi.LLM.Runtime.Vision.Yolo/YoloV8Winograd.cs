using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static Maomi.LLM.Runtime.Models.Vision.Yolo.YoloV8Plan;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

// F(2x2, 3x3). Five adjacent 4x4 tiles produce two rows of ten pixels on AVX2 and AVX-512.
// Scratch keeps the six-tile pitch shared with SSE2 and AVX-512, so all three
// kernels use the same transform offsets and weight layout.
internal sealed partial class YoloV8Convolution
{
    private int WinogradTiles => Avx2.IsSupported && Fma.IsSupported ? 5 : 6;
    internal int WinogradUnits { get; }
    internal int ScratchElements { get; }
    internal int ScratchOffset { get; set; }
    private const int ProductElements = 16 * 6 * 16;
    private static int ScratchPerRow(int channels) => 16 * 6 * channels + 2 * ProductElements;

    private static Memory<float> TransformWeights(ReadOnlySpan<float> weights, int inputs, int outputs)
    {
        var panels = AllocateAligned(16 * inputs * outputs);
        var packed = panels.Span;
        Span<double> middle = stackalloc double[12];
        for (int o = 0; o < outputs; o++)
        for (int i = 0; i < inputs; i++)
        {
            int start = (o * inputs + i) * 9;
            for (int x = 0; x < 3; x++)
            {
                double a = weights[start + x];
                double b = weights[start + 3 + x];
                double c = weights[start + 6 + x];
                middle[x] = a;
                middle[3 + x] = (a + b + c) * 0.5;
                middle[6 + x] = (a - b + c) * 0.5;
                middle[9 + x] = c;
            }
            for (int y = 0; y < 4; y++)
            {
                double a = middle[y * 3];
                double b = middle[y * 3 + 1];
                double c = middle[y * 3 + 2];
                int offset = ((o / 16 * 16 + y * 4) * inputs + i) * 16 + o % 16;
                packed[offset] = (float)a;
                packed[offset + 16 * inputs] = (float)((a + b + c) * 0.5);
                packed[offset + 32 * inputs] = (float)((a - b + c) * 0.5);
                packed[offset + 48 * inputs] = (float)c;
            }
        }
        return panels;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Winograd(Span<float> workspace, Step step, int first, int last)
    {
        var source = step.Source;
        var target = step.Target;
        int inputs = source.Channels;
        bool split = WinogradUnits == source.Size;
        int width = split ? 10 : source.Size;
        int tiles = WinogradTiles;
        fixed (float* arena = workspace, weights = _weights.Span, bias = _bias)
        {
            for (int unit = first; unit < last; unit++)
            {
                int pair = split ? unit / 2 : unit;
                int offset = split ? (unit & 1) * width : 0;
                float* patch = arena + ScratchOffset + unit * ScratchPerRow(inputs);
                float* product = patch + 16 * 6 * inputs;
                float* row = arena + source.Start + (pair * 2 - 1) * source.Row + (offset - 1) * source.Pixel;
                float* dest = arena + target.Start + pair * 2 * target.Row + offset * target.Pixel;
                float* skip = step.Extra is { } residual
                    ? arena + residual.Start + pair * 2 * residual.Row + offset * residual.Pixel : null;
                if (unit > first && width >= 80 &&
                    SameWindow(row, source, width + 2, 4, 2) &&
                    (step.Extra is null || SameWindow(skip, step.Extra, width, 2, 2)))
                {
                    CopyRow(dest, target, 2);
                    CopyRow(dest + target.Row, target, 2);
                    continue;
                }
                for (int col = 0; col < width; col += 2 * tiles)
                {
                    int x = Math.Min(col, width - 2 * tiles);
                    int block = 0;
                    if (Avx512F.IsSupported && UsesAvx512 && tiles == 5 && inputs % 16 == 0)
                    {
                        TransformInput512(row + x * source.Pixel, source.Row, source.Pixel, patch, inputs);
                        for (; block + 32 <= target.Channels; block += 32)
                        {
                            MultiplyPair512(patch, weights + 16 * block * inputs, product, inputs);
                            float* output = dest + x * target.Pixel + block;
                            TransformOutput512(product, bias + block, output, target.Row, target.Pixel);
                            TransformOutput512(product + ProductElements, bias + block + 16, output + 16,
                                target.Row, target.Pixel);
                        }
                    }
                    else
                    {
                        for (int t = 0; t < tiles; t++)
                            TransformInput(row + (x + 2 * t) * source.Pixel, source.Row, source.Pixel,
                                patch + t * inputs, inputs);
                    }
                    for (; block < target.Channels; block += 16)
                    {
                        Multiply(patch, weights + 16 * block * inputs, product, inputs);
                        TransformOutput(product, bias + block, dest + x * target.Pixel + block,
                            target.Row, target.Pixel, tiles);
                    }
                }
                Activate(dest, skip, width, target.Pixel, target.Channels);
                Activate(dest + target.Row, skip == null ? null : skip + target.Row, width, target.Pixel, target.Channels);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ReadRow(float* input, int pixel, out Vector256<float> a, out Vector256<float> b,
        out Vector256<float> c, out Vector256<float> d)
    {
        var x0 = Vector256.Load(input);
        var x1 = Vector256.Load(input + pixel);
        var x2 = Vector256.Load(input + 2 * pixel);
        var x3 = Vector256.Load(input + 3 * pixel);
        a = x0 - x2;
        b = x1 + x2;
        c = x2 - x1;
        d = x1 - x3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void WriteColumn(float* output, int stride, Vector256<float> a, Vector256<float> b,
        Vector256<float> c, Vector256<float> d)
    {
        (a - c).Store(output);
        (b + c).Store(output + stride);
        (c - b).Store(output + 2 * stride);
        (b - d).Store(output + 3 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void TransformInput(float* source, int row, int pixel, float* dest, int inputs)
    {
        int step = inputs * 6;
        for (int i = 0; i < inputs; i += 8)
        {
            ReadRow(source + i, pixel, out var a0, out var a1, out var a2, out var a3);
            ReadRow(source + row + i, pixel, out var b0, out var b1, out var b2, out var b3);
            ReadRow(source + 2 * row + i, pixel, out var c0, out var c1, out var c2, out var c3);
            ReadRow(source + 3 * row + i, pixel, out var d0, out var d1, out var d2, out var d3);
            WriteColumn(dest + i, 4 * step, a0, b0, c0, d0);
            WriteColumn(dest + step + i, 4 * step, a1, b1, c1, d1);
            WriteColumn(dest + 2 * step + i, 4 * step, a2, b2, c2, d2);
            WriteColumn(dest + 3 * step + i, 4 * step, a3, b3, c3, d3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Multiply(float* patch, float* weights, float* product, int inputs)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            for (int k = 0; k < 16; k++, patch += inputs * 6, weights += inputs * 16, product += 96)
            for (int i = 0; i < inputs; i += 32)
            {
                // Short partial sums limit rounding drift from separate multiply/add.
                int depth = Math.Min(32, inputs - i);
                Tile128(patch + i, inputs, 0, depth, depth, weights + i * 16,
                    i == 0 ? null : product, 16, product, 16, 1);
            }
            return;
        }
        for (int k = 0; k < 16; k++, patch += inputs * 6, product += 96)
        {
            var a0 = Vector256<float>.Zero;
            var a1 = a0;
            var b0 = a0;
            var b1 = a0;
            var c0 = a0;
            var c1 = a0;
            var d0 = a0;
            var d1 = a0;
            var e0 = a0;
            var e1 = a0;
            float* b = patch + inputs;
            float* c = b + inputs;
            float* d = c + inputs;
            float* e = d + inputs;
            for (nint i = 0; i < inputs; i++, weights += 16)
            {
                var lo = Avx.LoadVector256(weights);
                var hi = Avx.LoadVector256(weights + 8);
                var v = Avx.BroadcastScalarToVector256(patch + i);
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
            Avx.Store(product, a0);
            Avx.Store(product + 8, a1);
            Avx.Store(product + 16, b0);
            Avx.Store(product + 24, b1);
            Avx.Store(product + 32, c0);
            Avx.Store(product + 40, c1);
            Avx.Store(product + 48, d0);
            Avx.Store(product + 56, d1);
            Avx.Store(product + 64, e0);
            Avx.Store(product + 72, e1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Reduce(float* p, out Vector256<float> left, out Vector256<float> right)
    {
        var a = Vector256.Load(p);
        var b = Vector256.Load(p + 96);
        var c = Vector256.Load(p + 192);
        var d = Vector256.Load(p + 288);
        left = a + (b + c);
        right = (b - c) - d;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void TransformOutput(float* p, float* bias, float* output, int row, int pixel, int tiles)
    {
        for (int t = 0; t < tiles; t++, p += 16, output += 2 * pixel)
        for (int i = 0; i < 16; i += 8)
        {
            Reduce(p + i, out var a0, out var a1);
            Reduce(p + i + 384, out var b0, out var b1);
            Reduce(p + i + 768, out var c0, out var c1);
            Reduce(p + i + 1152, out var d0, out var d1);
            var offset = Vector256.Load(bias + i);
            ((a0 + (b0 + c0)) + offset).Store(output + i);
            ((a1 + (b1 + c1)) + offset).Store(output + i + pixel);
            (((b0 - c0) - d0) + offset).Store(output + i + row);
            (((b1 - c1) - d1) + offset).Store(output + i + row + pixel);
        }
    }
}
