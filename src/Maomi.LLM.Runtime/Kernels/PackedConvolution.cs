using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels;

/// <summary>Immutable OIHW weights packed for one channels-last image. FP32, AVX2 and FMA only.
/// Supports same padding and a bounded set of dense and depthwise geometries.</summary>
public sealed class PackedConvolution
{
    private readonly float[] _weights;
    private readonly int _inputs, _outputs, _size;
    private readonly bool _depthwise;

    private PackedConvolution(float[] weights, int inputs, int outputs, int size, bool depthwise)
        => (_weights, _inputs, _outputs, _size, _depthwise) = (weights, inputs, outputs, size, depthwise);

    public static int PackedElements(int inputs, int outputs, int size, bool depthwise)
    {
        if (inputs is < 1 or > 4096 || outputs is < 16 or > 4096 || outputs % 8 != 0)
            throw new ArgumentException("Unsupported channel count.");
        if (depthwise)
        {
            if (inputs != outputs || size is not (3 or 5)) throw new ArgumentException("Depthwise geometry.");
            return checked(outputs * size * size);
        }
        if (size != 1 && !(size == 3 && inputs <= 24)) throw new ArgumentException("Dense kernel geometry.");
        return checked(((outputs + 15) & ~15) * inputs * size * size);
    }

    public static PackedConvolution Pack(ReadOnlySpan<float> weights, int inputs, int outputs,
        int size, bool depthwise, CancellationToken ct = default)
    {
        int count = PackedElements(inputs, outputs, size, depthwise);
        int area = size * size, inner = depthwise ? area : inputs * area;
        if (weights.Length != outputs * inner) throw new ArgumentException("OIHW weight extent.");
        ct.ThrowIfCancellationRequested();
        var packed = new float[count];
        if (depthwise)
        {
            for (int k = 0; k < area; k++)
            {
                ct.ThrowIfCancellationRequested();
                for (int c = 0; c < inputs; c++) packed[k * inputs + c] = weights[c * area + k];
            }
        }
        else
        {
            // Each 16-output panel is contiguous in K. Overlap the final eight outputs if needed.
            for (int panel = 0; panel < outputs; panel += 16)
            {
                int start = Math.Min(panel, outputs - 16);
                for (int k = 0; k < inner; k++)
                {
                    if ((k & 255) == 0) ct.ThrowIfCancellationRequested();
                    int source = (k % inputs) * area + k / inputs;
                    for (int i = 0; i < 16; i++)
                        packed[panel * inner + k * 16 + i] = weights[(start + i) * inner + source];
                }
            }
        }
        ct.ThrowIfCancellationRequested();
        return new(packed, inputs, outputs, size, depthwise);
    }

    /// <summary>Input and output are HWC, except that a 3x3 stem may directly read planar CHW input.
    /// Bias is one value per output channel. Strides are 1 or 2, with equal padding on both sides.</summary>
    public void Run(CpuKernelDispatch cpu, ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> y,
        int height, int width, int strideY, int strideX, bool planarInput = false, CancellationToken ct = default)
    {
        if (!cpu.UsesFp32Fma) throw new NotSupportedException("FP32 AVX2/FMA policy required.");
        if (height <= 0 || width <= 0 || strideY is not (1 or 2) || strideX is not (1 or 2) ||
            (_size == 1 && (strideX != 1 || strideY != 1)) || (planarInput && (_depthwise || _size != 3)))
            throw new ArgumentException("Unsupported input layout or stride.");
        int oh = (height - 1) / strideY + 1, ow = (width - 1) / strideX + 1;
        if (x.Length != checked(height * width * _inputs) || y.Length != checked(oh * ow * _outputs) ||
            bias.Length != _outputs) throw new ArgumentException("Convolution extents.");
        TensorOps.RequireDistinct(x, y);
        TensorOps.RequireDistinct(bias, y);
        ct.ThrowIfCancellationRequested();
        if (_depthwise) Depthwise(x, bias, y, height, width, oh, ow, strideY, strideX, ct);
        else if (_size == 1) Dense(x, bias, y, _inputs, height * width, ct);
        else Stem(x, bias, y, height, width, oh * ow, ow, strideY, strideX, planarInput, ct);
        ct.ThrowIfCancellationRequested();
    }

    private void Stem(ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> y, int h, int w,
        int pixels, int ow, int sy, int sx, bool planar, CancellationToken ct)
    {
        int inner = 9 * _inputs;
        // For three channels, fit eight six-pixel tiles in the 1296-float stack budget.
        int block = 6 * (24 / _inputs);
        Span<float> tile = stackalloc float[block * inner];
        for (int first = 0; first < pixels;)
        {
            int rows = Math.Min(block, pixels - first);
            for (int r = 0; r < rows; r++)
            {
                int top = (first + r) / ow * sy - 1, left = (first + r) % ow * sx - 1;
                // The interior of a planar three-channel image needs no per-tap
                // border handling. Preserve the packed tap-major channel order.
                if (planar && _inputs == 3 && top >= 0 && top < h - 2 && left >= 0 && left < w - 2)
                {
                    int plane = h * w;
                    int pixel = top * w + left;
                    var dst = tile.Slice(r * 27, 27);
                    for (int j = 0; j < 27; j += 9, pixel += w)
                    {
                        dst[j] = x[pixel]; dst[j + 1] = x[pixel + plane]; dst[j + 2] = x[pixel + 2 * plane];
                        dst[j + 3] = x[pixel + 1]; dst[j + 4] = x[pixel + plane + 1]; dst[j + 5] = x[pixel + 2 * plane + 1];
                        dst[j + 6] = x[pixel + 2]; dst[j + 7] = x[pixel + plane + 2]; dst[j + 8] = x[pixel + 2 * plane + 2];
                    }
                    continue;
                }
                for (int i = 0; i < 9; i++)
                {
                    int row = top + i / 3, col = left + i % 3;
                    var dest = tile.Slice(r * inner + i * _inputs, _inputs);
                    if ((uint)row >= h || (uint)col >= w) { dest.Clear(); continue; }
                    int pixel = row * w + col;
                    if (planar)
                        for (int c = 0; c < _inputs; c++) dest[c] = x[c * h * w + pixel];
                    else x.Slice(pixel * _inputs, _inputs).CopyTo(dest);
                }
            }
            Dense(tile, bias, y[(first * _outputs)..], inner, rows, ct);
            first += rows;
        }
    }

    private void Dense(ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> y,
        int k, int rows, CancellationToken ct)
    {
        ref float input = ref MemoryMarshal.GetReference(x);
        ref float weights = ref MemoryMarshal.GetArrayDataReference(_weights);
        ref float output = ref MemoryMarshal.GetReference(y);
        int n = _outputs;
        for (int j = 0; j < n; j += 16)
        {
            int col = Math.Min(j, n - 16);
            var b0 = Vector256.Create(bias.Slice(col, 8));
            var b1 = Vector256.Create(bias.Slice(col + 8, 8));
            int row = 0;
            for (; row <= rows - 6; row += 6)
            {
                ct.ThrowIfCancellationRequested();
                Tile(ref Unsafe.Add(ref input, row * k), ref Unsafe.Add(ref weights, j * k),
                    ref Unsafe.Add(ref output, row * n + col), k, n, b0, b1);
            }
            for (; row < rows; row++)
            {
                ct.ThrowIfCancellationRequested();
                var a = b0; var b = b1;
                for (int p = 0; p < k; p++)
                {
                    var value = Vector256.Create(x[row * k + p]);
                    int offset = j * k + p * 16;
                    a = Fma.MultiplyAdd(value, Vector256.LoadUnsafe(ref weights, (nuint)offset), a);
                    b = Fma.MultiplyAdd(value, Vector256.LoadUnsafe(ref weights, (nuint)(offset + 8)), b);
                }
                Store(ref output, row * n + col, a, b);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(ref float output, int offset, Vector256<float> a, Vector256<float> b)
    {
        a.StoreUnsafe(ref output, (nuint)offset);
        b.StoreUnsafe(ref output, (nuint)(offset + 8));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(ref Vector256<float> a, ref Vector256<float> b,
        Vector256<float> w0, Vector256<float> w1, float value)
    {
        var v = Vector256.Create(value);
        a = Fma.MultiplyAdd(v, w0, a);
        b = Fma.MultiplyAdd(v, w1, b);
    }

    // Six pixels share two weight vectors. Twelve independent sums hide FMA latency.
    private static void Tile(ref float x, ref float w, ref float y, int k, int n,
        Vector256<float> b0, Vector256<float> b1)
    {
        var a0 = b0; var a1 = b1; var a2 = b0; var a3 = b1;
        var a4 = b0; var a5 = b1; var a6 = b0; var a7 = b1;
        var a8 = b0; var a9 = b1; var a10 = b0; var a11 = b1;
        ref float row1 = ref Unsafe.Add(ref x, k);
        ref float row2 = ref Unsafe.Add(ref x, 2 * k);
        ref float row3 = ref Unsafe.Add(ref x, 3 * k);
        ref float row4 = ref Unsafe.Add(ref x, 4 * k);
        ref float row5 = ref Unsafe.Add(ref x, 5 * k);
        ref float panel = ref w;
        for (nint p = 0; p < k; p++, panel = ref Unsafe.Add(ref panel, 16))
        {
            var w0 = Vector256.LoadUnsafe(ref panel);
            var w1 = Vector256.LoadUnsafe(ref panel, 8);
            Add(ref a0, ref a1, w0, w1, Unsafe.Add(ref x, p));
            Add(ref a2, ref a3, w0, w1, Unsafe.Add(ref row1, p));
            Add(ref a4, ref a5, w0, w1, Unsafe.Add(ref row2, p));
            Add(ref a6, ref a7, w0, w1, Unsafe.Add(ref row3, p));
            Add(ref a8, ref a9, w0, w1, Unsafe.Add(ref row4, p));
            Add(ref a10, ref a11, w0, w1, Unsafe.Add(ref row5, p));
        }
        Store(ref y, 0, a0, a1); Store(ref y, n, a2, a3);
        Store(ref y, 2 * n, a4, a5); Store(ref y, 3 * n, a6, a7);
        Store(ref y, 4 * n, a8, a9); Store(ref y, 5 * n, a10, a11);
    }

    private static void DepthwiseFour(ref float input, ref float weights, ref float bias, ref float output,
        int channels, int size, int stride, int rows)
    {
        for (int c = 0; c < channels; c += 16)
        {
            int start = Math.Min(c, channels - 16);
            var a0 = Vector256.LoadUnsafe(ref bias, (nuint)start);
            var a1 = Vector256.LoadUnsafe(ref bias, (nuint)(start + 8));
            var b0 = a0; var b1 = a1; var d0 = a0; var d1 = a1; var e0 = a0; var e1 = a1;
            nint tap = start;
            for (int r = 0; r < rows; r++)
            {
                ref float line = ref Unsafe.Add(ref input, r * stride + start);
                for (nint x = 0; x < size * channels; x += channels, tap += channels)
                {
                    var w0 = Vector256.LoadUnsafe(ref weights, (nuint)tap);
                    var w1 = Vector256.LoadUnsafe(ref weights, (nuint)(tap + 8));
                    Multiply(ref a0, ref a1, ref Unsafe.Add(ref line, x), w0, w1);
                    Multiply(ref b0, ref b1, ref Unsafe.Add(ref line, x + channels), w0, w1);
                    Multiply(ref d0, ref d1, ref Unsafe.Add(ref line, x + 2 * channels), w0, w1);
                    Multiply(ref e0, ref e1, ref Unsafe.Add(ref line, x + 3 * channels), w0, w1);
                }
            }
            Store(ref output, start, a0, a1);
            Store(ref output, start + channels, b0, b1);
            Store(ref output, start + 2 * channels, d0, d1);
            Store(ref output, start + 3 * channels, e0, e1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Multiply(ref Vector256<float> lo, ref Vector256<float> hi, ref float x,
        Vector256<float> w0, Vector256<float> w1)
    {
        lo = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref x), w0, lo);
        hi = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref x, 8), w1, hi);
    }

    private void Depthwise(ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> y, int h, int w,
        int oh, int ow, int sy, int sx, CancellationToken ct)
    {
        int channels = _inputs, size = _size, radius = size / 2;
        ref float input = ref MemoryMarshal.GetReference(x);
        ref float weights = ref MemoryMarshal.GetArrayDataReference(_weights);
        ref float output = ref MemoryMarshal.GetReference(y);
        ref float initial = ref MemoryMarshal.GetReference(bias);
        for (int r = 0; r < oh; r++)
        {
            int top = r * sy - radius;
            int y0 = Math.Max(0, -top), y1 = Math.Min(size, h - top);
            for (int col = 0; col < ow; col++)
            {
                ct.ThrowIfCancellationRequested();
                int left = col * sx - radius;
                int x0 = Math.Max(0, -left), x1 = Math.Min(size, w - left);
                int dest = (r * ow + col) * channels;
                if (sx == 1 && left >= 0 && left <= w - size - 3)
                {
                    // Four horizontally adjacent outputs share every weight and row bound.
                    DepthwiseFour(ref Unsafe.Add(ref input, ((top + y0) * w + left) * channels),
                        ref Unsafe.Add(ref weights, y0 * size * channels), ref initial,
                        ref Unsafe.Add(ref output, dest), channels, size, w * channels, y1 - y0);
                    col += 3;
                    continue;
                }
                int block = Math.Min(32, channels);
                for (int c = 0; c < channels; c += block)
                {
                    int start = Math.Min(c, channels - block);
                    var a = Vector256.LoadUnsafe(ref initial, (nuint)start);
                    var b = Vector256.LoadUnsafe(ref initial, (nuint)(start + 8));
                    var d = block >= 24 ? Vector256.LoadUnsafe(ref initial, (nuint)(start + 16)) : default;
                    var e = block == 32 ? Vector256.LoadUnsafe(ref initial, (nuint)(start + 24)) : default;
                    for (int ky = y0; ky < y1; ky++)
                    {
                        int pos = ((top + ky) * w + left + x0) * channels + start;
                        int tap = (ky * size + x0) * channels + start;
                        for (int kx = x0; kx < x1; kx++, pos += channels, tap += channels)
                        {
                            a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref input, (nuint)pos), Vector256.LoadUnsafe(ref weights, (nuint)tap), a);
                            b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref input, (nuint)(pos + 8)), Vector256.LoadUnsafe(ref weights, (nuint)(tap + 8)), b);
                            if (block >= 24) d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref input, (nuint)(pos + 16)), Vector256.LoadUnsafe(ref weights, (nuint)(tap + 16)), d);
                            if (block == 32) e = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref input, (nuint)(pos + 24)), Vector256.LoadUnsafe(ref weights, (nuint)(tap + 24)), e);
                        }
                    }
                    Store(ref output, dest + start, a, b);
                    if (block >= 24) d.StoreUnsafe(ref output, (nuint)(dest + start + 16));
                    if (block == 32) e.StoreUnsafe(ref output, (nuint)(dest + start + 24));
                }
            }
        }
    }
}
