using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Pack 16 adjacent output positions for at most 16 input channels at once.
    // This keeps a 3x3 patch under 10 KiB per worker and reuses it across all filters.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SpatialRows(Instruction n, ReadOnlySpan<float> x, ReadOnlySpan<float> w,
        ReadOnlySpan<float> bias, Span<float> y, int first, int end, CancellationToken ct, bool relu)
    {
        var shape = n.Inputs[0].Shape;
        int inputs = shape[1], height = shape[2], width = shape[3], k = n.Kernel[0];
        int outputs = n.Shape[1], ow = n.Shape[3], plane = n.Shape[2] * ow;
        int stride = n.Strides[1], inner = inputs * k * k;
        Span<Vector256<float>> patch = stackalloc Vector256<float>[2 * 16 * 9];
        for (int row = first; row < end; row++)
        {
            int top = row * n.Strides[0] - n.Pads[0];
            for (int tile = 0; tile < ow; tile += 16)
            {
                ct.ThrowIfCancellationRequested();
                // A short tail may recompute pixels in this worker's own row.
                int col = Math.Min(tile, ow - 16);
                int left = col * stride - n.Pads[1];
                for (int c = 0; c < inputs; c += 16)
                {
                    int stop = Math.Min(c + 16, inputs);
                    int p = 0;
                    for (int i = c; i < stop; i++)
                    for (int r = 0; r < k; r++)
                    {
                        int iy = top + r;
                        if ((uint)iy >= (uint)height)
                        {
                            patch.Slice(p, k * 2).Clear();
                            p += k * 2;
                            continue;
                        }
                        var src = x.Slice((i * height + iy) * width, width);
                        // Interior taps share a single extent check. At stride two
                        // the central tap is already in the odd lanes of the first loads.
                        if (left >= 0 && left <= width - 16 * stride - (k - 1))
                        {
                            ref float start = ref MemoryMarshal.GetReference(src[left..]);
                            var a = Vector256.LoadUnsafe(ref start);
                            var b = Vector256.LoadUnsafe(ref start, 8);
                            if (stride == 1)
                            {
                                patch[p++] = a;
                                patch[p++] = b;
                                patch[p++] = Vector256.LoadUnsafe(ref start, 1);
                                patch[p++] = Vector256.LoadUnsafe(ref start, 9);
                                if (k == 3)
                                {
                                    patch[p++] = Vector256.LoadUnsafe(ref start, 2);
                                    patch[p++] = Vector256.LoadUnsafe(ref start, 10);
                                }
                            }
                            else
                            {
                                var c0 = Vector256.LoadUnsafe(ref start, 16);
                                var d = Vector256.LoadUnsafe(ref start, 24);
                                patch[p++] = Even(a, b);
                                patch[p++] = Even(c0, d);
                                patch[p++] = Odd(a, b);
                                patch[p++] = Odd(c0, d);
                                if (k == 3)
                                {
                                    patch[p++] = Even(Vector256.LoadUnsafe(ref start, 2), Vector256.LoadUnsafe(ref start, 10));
                                    patch[p++] = Even(Vector256.LoadUnsafe(ref start, 18), Vector256.LoadUnsafe(ref start, 26));
                                }
                            }
                            continue;
                        }
                        for (int j = 0; j < k; j++, p += 2)
                        {
                            int offset = left + j;
                            if (offset >= 0 && offset <= width - 16 * stride)
                            {
                                ref float pixel = ref MemoryMarshal.GetReference(src[offset..]);
                                var v0 = Vector256.LoadUnsafe(ref pixel);
                                var v1 = Vector256.LoadUnsafe(ref pixel, 8);
                                if (stride == 1)
                                {
                                    patch[p] = v0;
                                    patch[p + 1] = v1;
                                }
                                else
                                {
                                    patch[p] = Even(v0, v1);
                                    patch[p + 1] = Even(Vector256.LoadUnsafe(ref pixel, 16), Vector256.LoadUnsafe(ref pixel, 24));
                                }
                            }
                            else
                            {
                                var edge = MemoryMarshal.Cast<Vector256<float>, float>(patch.Slice(p, 2));
                                for (int z = 0; z < 16; z++, offset += stride)
                                    edge[z] = (uint)offset < (uint)width ? src[offset] : 0;
                            }
                        }
                    }
                    Accumulate(patch[..p], w, bias, y, outputs, inner, c * k * k, plane, row * ow + col, ct, relu && stop == inputs);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Even(Vector256<float> a, Vector256<float> b) =>
        Avx2.Permute4x64(Avx.Shuffle(a, b, 0x88).AsDouble(), 0xd8).AsSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Odd(Vector256<float> a, Vector256<float> b) =>
        Avx2.Permute4x64(Avx.Shuffle(a, b, 0xdd).AsDouble(), 0xd8).AsSingle();

    // A pixel tile is owned by one worker across every input block. Pack the
    // strided source once, then reuse it for every output channel.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PointwiseTiles(ReadOnlySpan<float> x, ReadOnlySpan<float> w, ReadOnlySpan<float> bias,
        Span<float> y, int inputs, int outputs, int plane, int first, int end, CancellationToken ct)
    {
        const int block = 128;
        Span<Vector256<float>> patch = stackalloc Vector256<float>[2 * Math.Min(inputs, block)];
        for (int tile = first; tile < end; tile++)
        for (int c = 0; c < inputs; c += block)
        {
            int pixel = tile * 16;
            int count = Math.Min(inputs - c, block);
            for (int i = 0, pos = c * plane + pixel; i < count; i++, pos += plane)
            {
                patch[2 * i] = Vector256.Create(x.Slice(pos, 8));
                patch[2 * i + 1] = Vector256.Create(x.Slice(pos + 8, 8));
            }
            Accumulate(patch[..(2 * count)], w, bias, y, outputs, inputs, c, plane, pixel, ct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Mac(ref Vector256<float> a, ref Vector256<float> b,
        Vector256<float> x, Vector256<float> y, float w)
    {
        var scale = Vector256.Create(w);
        a = Fma.MultiplyAdd(x, scale, a);
        b = Fma.MultiplyAdd(y, scale, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Positive(Vector256<float> v) =>
        Vector256.ConditionalSelect(Vector256.LessThanOrEqual(v, Vector256<float>.Zero), Vector256<float>.Zero, v);

    // Six filters share two adjacent input vectors. The packed patch covers
    // [offset, offset + patch.Length / 2) in each OIHW filter.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Accumulate(ReadOnlySpan<Vector256<float>> patch, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int outputs, int inner, int offset, int plane, int pixel, CancellationToken ct, bool relu = false)
    {
        for (int first = 0; first < outputs; first += 6)
        {
            if ((first & 255) == 0) ct.ThrowIfCancellationRequested();
            // The last group can overlap. Store only the new channels to avoid
            // adding a second copy of this input block to earlier partial sums.
            int o = Math.Min(first, outputs - 6);
            int pos = o * plane + pixel;
            // The planner validates the full output shape. Each of the six
            // planes contains 16 values from pixel onward, including the tail.
            ref float dst = ref MemoryMarshal.GetReference(output[pos..]);
            Vector256<float> a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5;
            if (offset == 0)
            {
                a0 = b0 = Vector256.Create(bias.IsEmpty ? 0f : bias[o]);
                a1 = b1 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 1]);
                a2 = b2 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 2]);
                a3 = b3 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 3]);
                a4 = b4 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 4]);
                a5 = b5 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 5]);
            }
            else
            {
                a0 = Vector256.LoadUnsafe(ref dst, 0);
                b0 = Vector256.LoadUnsafe(ref dst, 8);
                a1 = Vector256.LoadUnsafe(ref dst, (nuint)plane);
                b1 = Vector256.LoadUnsafe(ref dst, (nuint)(plane + 8));
                a2 = Vector256.LoadUnsafe(ref dst, (nuint)(2 * plane));
                b2 = Vector256.LoadUnsafe(ref dst, (nuint)(2 * plane + 8));
                a3 = Vector256.LoadUnsafe(ref dst, (nuint)(3 * plane));
                b3 = Vector256.LoadUnsafe(ref dst, (nuint)(3 * plane + 8));
                a4 = Vector256.LoadUnsafe(ref dst, (nuint)(4 * plane));
                b4 = Vector256.LoadUnsafe(ref dst, (nuint)(4 * plane + 8));
                a5 = Vector256.LoadUnsafe(ref dst, (nuint)(5 * plane));
                b5 = Vector256.LoadUnsafe(ref dst, (nuint)(5 * plane + 8));
            }
            // At least six full filters remain. The patch contains exactly
            // two vectors for each weight in the current input block.
            ref float w0 = ref MemoryMarshal.GetReference(weights[(o * inner + offset)..]);
            ref float w1 = ref Unsafe.Add(ref w0, inner);
            ref float w2 = ref Unsafe.Add(ref w0, 2 * inner);
            ref float w3 = ref Unsafe.Add(ref w0, 3 * inner);
            ref float w4 = ref Unsafe.Add(ref w0, 4 * inner);
            ref float w5 = ref Unsafe.Add(ref w0, 5 * inner);
            ref var pair = ref MemoryMarshal.GetReference(patch);
            nint k = patch.Length / 2, j = 0;
            for (; j + 1 < k; j += 2, pair = ref Unsafe.Add(ref pair, 4))
            {
                var a = pair;
                var b = Unsafe.Add(ref pair, 1);
                Mac(ref a0, ref b0, a, b, Unsafe.Add(ref w0, j));
                Mac(ref a1, ref b1, a, b, Unsafe.Add(ref w1, j));
                Mac(ref a2, ref b2, a, b, Unsafe.Add(ref w2, j));
                Mac(ref a3, ref b3, a, b, Unsafe.Add(ref w3, j));
                Mac(ref a4, ref b4, a, b, Unsafe.Add(ref w4, j));
                Mac(ref a5, ref b5, a, b, Unsafe.Add(ref w5, j));
                a = Unsafe.Add(ref pair, 2);
                b = Unsafe.Add(ref pair, 3);
                Mac(ref a0, ref b0, a, b, Unsafe.Add(ref w0, j + 1));
                Mac(ref a1, ref b1, a, b, Unsafe.Add(ref w1, j + 1));
                Mac(ref a2, ref b2, a, b, Unsafe.Add(ref w2, j + 1));
                Mac(ref a3, ref b3, a, b, Unsafe.Add(ref w3, j + 1));
                Mac(ref a4, ref b4, a, b, Unsafe.Add(ref w4, j + 1));
                Mac(ref a5, ref b5, a, b, Unsafe.Add(ref w5, j + 1));
            }
            if (j < k)
            {
                var a = pair;
                var b = Unsafe.Add(ref pair, 1);
                Mac(ref a0, ref b0, a, b, Unsafe.Add(ref w0, j));
                Mac(ref a1, ref b1, a, b, Unsafe.Add(ref w1, j));
                Mac(ref a2, ref b2, a, b, Unsafe.Add(ref w2, j));
                Mac(ref a3, ref b3, a, b, Unsafe.Add(ref w3, j));
                Mac(ref a4, ref b4, a, b, Unsafe.Add(ref w4, j));
                Mac(ref a5, ref b5, a, b, Unsafe.Add(ref w5, j));
            }
            if (relu)
            {
                a0 = Positive(a0); b0 = Positive(b0);
                a1 = Positive(a1); b1 = Positive(b1);
                a2 = Positive(a2); b2 = Positive(b2);
                a3 = Positive(a3); b3 = Positive(b3);
                a4 = Positive(a4); b4 = Positive(b4);
                a5 = Positive(a5); b5 = Positive(b5);
            }
            if (o == first)
            {
                a0.StoreUnsafe(ref dst, 0);
                b0.StoreUnsafe(ref dst, 8);
                a1.StoreUnsafe(ref dst, (nuint)plane);
                b1.StoreUnsafe(ref dst, (nuint)(plane + 8));
            }
            if (o + 2 >= first)
            {
                a2.StoreUnsafe(ref dst, (nuint)(2 * plane));
                b2.StoreUnsafe(ref dst, (nuint)(2 * plane + 8));
                a3.StoreUnsafe(ref dst, (nuint)(3 * plane));
                b3.StoreUnsafe(ref dst, (nuint)(3 * plane + 8));
            }
            a4.StoreUnsafe(ref dst, (nuint)(4 * plane));
            b4.StoreUnsafe(ref dst, (nuint)(4 * plane + 8));
            a5.StoreUnsafe(ref dst, (nuint)(5 * plane));
            b5.StoreUnsafe(ref dst, (nuint)(5 * plane + 8));
        }
    }

    // A padded row ring avoids per-pixel bounds checks at the edges. Refill just
    // one row for each step. Each output channel is independent.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Depthwise(ReadOnlySpan<float> x, ReadOnlySpan<float> w, ReadOnlySpan<float> bias,
        Span<float> y, int height, int width, int k, int first, int end, CancellationToken ct)
    {
        int half = k / 2, pitch = width + k - 1, plane = height * width;
        Span<float> rows = stackalloc float[k * pitch];
        Span<int> offsets = stackalloc int[7];
        rows.Clear();
        for (int channel = first; channel < end; channel++)
        {
            var init = Vector256.Create(bias.IsEmpty ? 0f : bias[channel]);
            var kernel = w.Slice(channel * k * k, k * k);
            int src = channel * plane;
            for (int r = 0; r < height + k - 1; r++)
            {
                var row = rows.Slice(r % k * pitch + half, width);
                if ((uint)(r - half) < (uint)height)
                    x.Slice(src + (r - half) * width, width).CopyTo(row);
                else row.Clear();
                if (r < k - 1) continue;
                ct.ThrowIfCancellationRequested();
                int dest = src + (r + 1 - k) * width;
                for (int j = 0; j < k; j++) offsets[j] = (r + 1 + j) % k * pitch;
                int col = 0;
                for (; col <= width - 32; col += 32)
                {
                    var a = init;
                    var b = init;
                    var c = init;
                    var d = init;
                    int t = 0;
                    for (int j = 0; j < k; j++)
                    {
                        // A padded row has width + k - 1 entries. All k windows
                        // of 32 pixels stay within this row.
                        ref float srcRow = ref rows[offsets[j] + col];
                        for (int u = 0; u < k; u++)
                        {
                            var weight = Vector256.Create(kernel[t++]);
                            a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref srcRow, (nuint)u), weight, a);
                            b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref srcRow, (nuint)(u + 8)), weight, b);
                            c = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref srcRow, (nuint)(u + 16)), weight, c);
                            d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref srcRow, (nuint)(u + 24)), weight, d);
                        }
                    }
                    a.CopyTo(y[(dest + col)..]);
                    b.CopyTo(y[(dest + col + 8)..]);
                    c.CopyTo(y[(dest + col + 16)..]);
                    d.CopyTo(y[(dest + col + 24)..]);
                }
                for (; col < width; col += 8)
                {
                    int left = Math.Min(col, width - 8);
                    var acc = init;
                    int t = 0;
                    for (int j = 0; j < k; j++)
                    for (int u = 0; u < k; u++)
                        acc = Fma.MultiplyAdd(Vector256.Create(rows.Slice(offsets[j] + left + u, 8)),
                            Vector256.Create(kernel[t++]), acc);
                    acc.CopyTo(y[(dest + left)..]);
                }
            }
        }
    }

    private static void TransposeRows(ReadOnlySpan<float> x, ReadOnlySpan<float> weights, Span<float> y,
        int[] shape, int channels, int start, int end, CancellationToken ct)
    {
        int width = shape[3], plane = shape[2] * width;
        for (int o = 0; o < channels; o++)
        for (int row = start; row < end; row++)
        {
            ct.ThrowIfCancellationRequested();
            for (int col = 0; col < width; col += 8)
            {
                if ((col & 4095) == 0) ct.ThrowIfCancellationRequested();
                int src = row * width + col;
                var a = Vector256<float>.Zero;
                var b = a;
                var c = a;
                var d = a;
                for (int i = 0; i < shape[1]; i++)
                {
                    if (i > 0 && (i & 1023) == 0) ct.ThrowIfCancellationRequested();
                    var v = Vector256.Create(x.Slice(i * plane + src, 8));
                    int j = (i * channels + o) * 4;
                    a += v * weights[j];
                    b += v * weights[j + 1];
                    c += v * weights[j + 2];
                    d += v * weights[j + 3];
                }
                int dst = (o * plane + row * width) * 4 + col * 2;
                Interleave(a, b, y[dst..]);
                Interleave(c, d, y[(dst + 2 * width)..]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Interleave(Vector256<float> a, Vector256<float> b, Span<float> y)
    {
        var lo = Avx.UnpackLow(a, b);
        var hi = Avx.UnpackHigh(a, b);
        Avx.Permute2x128(lo, hi, 0x20).CopyTo(y);
        Avx.Permute2x128(lo, hi, 0x31).CopyTo(y[8..]);
    }
}
