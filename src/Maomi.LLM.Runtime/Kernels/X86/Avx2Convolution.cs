using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Kernels.X86;

/// <summary>Direct NCHW convolution of one batch element and group. Weights are OIHW.
/// Callers select this path when AVX2 is available. Packed tiles use caller-provided scratch.</summary>
internal static class Avx2Convolution
{
    private static void Validate(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int inputs, int outputs, int kernelSize)
    {
        if (inputs <= 0 || outputs <= 0 || checked(inputs * outputs * kernelSize) != weights.Length ||
            (!bias.IsEmpty && bias.Length != outputs))
            throw new ArgumentException("Convolution channel or weight count mismatch.");
        if (input.Overlaps(output) || weights.Overlaps(output) || bias.Overlaps(output))
            throw new ArgumentException("Convolution destination overlaps an input.");
    }

    // Specialize once per call to keep the CPU policy branch out of the inner loop.
    private readonly struct Fused;
    private readonly struct Separate;

    // Every finite binary32 product fits exactly in binary64, including products of
    // subnormals. Fusing the add thus preserves the scalar result and reduction order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> AddProduct<T>(Vector256<double> sum, Vector256<double> value, Vector256<double> weight)
        where T : struct
        => typeof(T) == typeof(Fused) ? Fma.MultiplyAdd(value, weight, sum) : Avx.Add(sum, Avx.Multiply(value, weight));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> LoadFour(ref float source, int index)
        => Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref source, (nuint)index));

    /// <summary>Unit-stride 1x1 convolution without padding.</summary>
    public static void Pointwise(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, CancellationToken ct = default,
        bool useFma = true, bool allowWide = false)
    {
        if (useFma && Fma.IsSupported)
            Pointwise<Fused>(input, weights, bias, output, plane, ct, allowWide);
        else
            Pointwise<Separate>(input, weights, bias, output, plane, ct, false);
    }

    private static void Pointwise<T>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, CancellationToken ct, bool allowWide) where T : struct
    {
        if (plane <= 0 || input.Length % plane != 0 || output.Length % plane != 0)
            throw new ArgumentException("Convolution plane mismatch.");
        int inputs = input.Length / plane, outputs = output.Length / plane;
        Validate(input, weights, bias, output, inputs, outputs, 1);
        ct.ThrowIfCancellationRequested();
        ref float src = ref MemoryMarshal.GetReference(input);

        // Four output channels share the same three widened input vectors. Each
        // accumulator belongs to four adjacent pixels and is rounded only on store.
        int tiledOutputs = outputs / 4 * 4;
        int tiledPixels = plane / 12 * 12;
        // Expand each weight only once when reused for at least eight tiles.
        // Keep the stack buffer bounded to 16 KiB even for very wide convolutions.
        Span<double> scales = inputs <= 512 && plane >= 96 && tiledOutputs != 0
            ? stackalloc double[4 * inputs] : default;
        for (int o = 0; o < tiledOutputs; o += 4)
        {
            var rows = weights.Slice(o * inputs, 4 * inputs);
            if (scales.IsEmpty)
                PointwiseBlock<T, float, float>(ref src, rows, bias, output, plane, o, ct);
            else
            {
                for (int j = 0; j < scales.Length; j += 4)
                    LoadFour(ref MemoryMarshal.GetReference(rows), j).CopyTo(scales[j..]);
                if (allowWide && Avx512F.IsSupported && plane % 48 == 0)
                    PointwiseBlock512(ref src, scales, bias, output, plane, o, ct);
                else
                    PointwiseBlock<T, double, float>(ref src, scales, bias, output, plane, o, ct);
            }
        }
        if (tiledPixels != plane || tiledOutputs != outputs)
            PointwiseTail<T>(input, weights, bias, output, plane, tiledOutputs, tiledPixels, ct);
        ct.ThrowIfCancellationRequested();
    }

    internal static bool TryPackedPointwise(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, Span<byte> scratch,
        bool allowWide, CancellationToken ct, int width = 0)
    {
        if (!TryPackedPointwiseCompact(input, weights, bias, output, plane, scratch, allowWide, ct,
            width, out int start, out int skip)) return false;
        if (skip != 0) ExpandRows(output, width, start, skip, ct);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    // A following elementwise operation can consume the compact prefix directly.
    // Each row stores width - skip values. Repeat column start - 1 after activation.
    // Convert one panel of contiguous OIHW rows and one spatial tile at a time.
    // The tile is shared by all four-channel groups in the panel. No persistent
    // model copy or stack expansion is required.
    // Compile the long SIMD loops at full optimization on first use. Otherwise
    // concurrent OCR sessions can spend the first batch in instrumented code.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool TryPackedPointwiseCompact(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, Span<byte> scratch,
        bool allowWide, CancellationToken ct, int width, out int start, out int skip)
    {
        start = skip = 0;
        if (!Avx2.IsSupported || !Fma.IsSupported || plane < 96 || plane % 12 != 0 ||
            input.Length % plane != 0 || output.Length % plane != 0)
            return false;
        int inputs = input.Length / plane, outputs = output.Length / plane;
        if (inputs is < 32 or > 512 || outputs < 64 || outputs % 4 != 0) return false;
        bool wide = allowWide && Avx512F.IsSupported && plane % 48 == 0;
        int maxTile = wide ? 48 : 12;
        Span<double> buffer = MemoryMarshal.Cast<byte, double>(scratch);
        if (buffer.Length < (64 + maxTile) * inputs) return false;
        Validate(input, weights, bias, output, inputs, outputs, 1);
        if (scratch.Overlaps(MemoryMarshal.AsBytes(input)) || scratch.Overlaps(MemoryMarshal.AsBytes(output)) ||
            scratch.Overlaps(MemoryMarshal.AsBytes(weights)) || scratch.Overlaps(MemoryMarshal.AsBytes(bias)))
            throw new ArgumentException("Pointwise scratch overlaps an operand.");
        ct.ThrowIfCancellationRequested();
        int sourcePlane = plane;
        if (width is >= 16 and <= 512 && plane % width == 0)
        {
            int height = plane / width;
            // Wide panels can finish with up to three AVX2 tiles instead of
            // retaining redundant columns to complete a 48-pixel tile.
            skip = RepeatedColumns(input, width, height, 12, out start, ct);
            plane -= skip * height;
        }
        int kept = width - skip;
        int panel = Math.Min(240, buffer.Length / inputs - maxTile) / 4 * 4;
        var scales = buffer[(maxTile * inputs)..];
        ref double packed = ref MemoryMarshal.GetReference(buffer);
        ref float src = ref MemoryMarshal.GetReference(input);
        for (int first = 0; first < outputs; first += panel)
        {
            int count = Math.Min(panel, outputs - first);
            ref float w = ref Unsafe.Add(ref MemoryMarshal.GetReference(weights), first * inputs);
            for (int j = 0; j < count * inputs; j += 4)
            {
                if ((j & 4095) == 0) ct.ThrowIfCancellationRequested();
                LoadFour(ref w, j).StoreUnsafe(ref MemoryMarshal.GetReference(scales), (nuint)j);
            }
            for (int x = 0; x < plane;)
            {
                int tile = wide && plane - x >= 48 ? 48 : 12;
                // Map a compact tile to contiguous runs of the original plane.
                // Each gap starts at start + row * kept in compact coordinates.
                for (int offset = 0; offset < tile;)
                {
                    int pos = x + offset;
                    int length = tile - offset;
                    if (skip != 0)
                    {
                        int gaps = pos < start ? 0 : 1 + (pos - start) / kept;
                        length = Math.Min(length, start + gaps * kept - pos);
                        pos += gaps * skip;
                    }
                    for (int i = 0; i < inputs; i++)
                    {
                        ref float p = ref Unsafe.Add(ref src, i * sourcePlane + pos);
                        int j = 0;
                        for (; j <= length - 4; j += 4)
                            LoadFour(ref p, j).StoreUnsafe(ref packed, (nuint)(i * tile + offset + j));
                        for (; j < length; j++)
                            Unsafe.Add(ref packed, i * tile + offset + j) = Unsafe.Add(ref p, j);
                    }
                    offset += length;
                }
                for (int o = 0; o < count; o += 4)
                {
                    var rows = scales.Slice(o * inputs, 4 * inputs);
                    if (tile == 48)
                        PointwiseBlock512(ref packed, rows, bias, output, plane, first + o, ct, x);
                    else
                        PointwiseBlock<Fused, double, double>(ref packed, rows, bias, output, plane, first + o, ct, x);
                }
                x += tile;
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    // Padding in short OCR lines often leaves a constant horizontal run in
    // every feature row. The values can differ across rows and channels.
    // A 1x1 kernel can evaluate a repeated column once, provided ALL channels
    // match bit for bit (including signed zero). Only the first row is a hint.
    internal static int RepeatedColumns(ReadOnlySpan<float> input, int width, int height, int tile,
        out int start, CancellationToken ct)
    {
        var bits = MemoryMarshal.Cast<float, int>(input);
        int longest = 0;
        start = 0;
        for (int i = 1, run = 0; i < width; i++)
        {
            run = bits[i] == bits[i - 1] ? run + 1 : 0;
            if (run > longest)
            {
                longest = run;
                start = i - run + 1;
            }
        }
        // Keep complete SIMD tiles and avoid moving data for short runs.
        while (longest >= 8 && longest * height % tile != 0) longest--;
        if (longest < 8) return 0;
        int rows = bits.Length / width;
        for (int row = 0; row < rows; row++)
        {
            if ((row & 63) == 0) ct.ThrowIfCancellationRequested();
            int pos = row * width + start;
            if (bits.Slice(pos, longest).ContainsAnyExcept(bits[pos - 1])) return 0;
        }
        return longest;
    }

    // The compact result occupies a prefix of the destination. Expand from
    // the end and move each suffix first so unread results cannot be lost.
    private static void ExpandRows(Span<float> output, int width, int start, int skip, CancellationToken ct)
    {
        int kept = width - skip;
        int from = output.Length / width * kept;
        for (int r = output.Length / width - 1; r >= 0; r--)
        {
            if ((r & 63) == 0) ct.ThrowIfCancellationRequested();
            from -= kept;
            var row = output.Slice(r * width, width);
            output.Slice(from + start, kept - start).CopyTo(row[(start + skip)..]);
            output.Slice(from, start).CopyTo(row);
            row.Slice(start, skip).Fill(row[start - 1]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> LoadPointwise4<TInput>(ref TInput p, int index) where TInput : unmanaged
        => typeof(TInput) == typeof(double)
            ? Vector256.LoadUnsafe(ref Unsafe.As<TInput, double>(ref p), (nuint)index)
            : LoadFour(ref Unsafe.As<TInput, float>(ref p), index);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> LoadPointwise8<TInput>(ref TInput p, int index) where TInput : unmanaged
        => typeof(TInput) == typeof(double)
            ? Vector512.LoadUnsafe(ref Unsafe.As<TInput, double>(ref p), (nuint)index)
            : Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref Unsafe.As<TInput, float>(ref p), (nuint)index));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Broadcast<TWeight>(ref TWeight row, int i) where TWeight : unmanaged
        => typeof(TWeight) == typeof(double)
            ? Vector256.Create(Unsafe.As<TWeight, double>(ref Unsafe.Add(ref row, i)))
            : Avx.ConvertToVector256Double(Vector128.Create(Unsafe.As<TWeight, float>(ref Unsafe.Add(ref row, i))));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PointwiseBlock<T, TWeight, TInput>(ref TInput src, ReadOnlySpan<TWeight> rows,
        ReadOnlySpan<float> bias, Span<float> output, int plane, int o, CancellationToken ct, int start = 0)
        where T : struct where TWeight : unmanaged where TInput : unmanaged
    {
        int inputs = rows.Length / 4;
        int tiledPixels = typeof(TInput) == typeof(double) ? start + 12 : plane / 12 * 12;
        ref TWeight w0 = ref MemoryMarshal.GetReference(rows);
        ref TWeight w1 = ref Unsafe.Add(ref w0, inputs);
        ref TWeight w2 = ref Unsafe.Add(ref w1, inputs);
        ref TWeight w3 = ref Unsafe.Add(ref w2, inputs);
        for (int x = start; x < tiledPixels; x += 12)
        {
            ct.ThrowIfCancellationRequested();
            var a0 = Vector256.Create(bias.IsEmpty ? 0d : bias[o]);
            var b0 = a0;
            var c0 = a0;
            var a1 = Vector256.Create(bias.IsEmpty ? 0d : bias[o + 1]);
            var b1 = a1;
            var c1 = a1;
            var a2 = Vector256.Create(bias.IsEmpty ? 0d : bias[o + 2]);
            var b2 = a2;
            var c2 = a2;
            var a3 = Vector256.Create(bias.IsEmpty ? 0d : bias[o + 3]);
            var b3 = a3;
            var c3 = a3;
            nint pixel = typeof(TInput) == typeof(double) ? 0 : x;
            for (int i = 0; i < inputs; i++, pixel += typeof(TInput) == typeof(double) ? 12 : plane)
            {
                if ((i & 255) == 255) ct.ThrowIfCancellationRequested();
                ref TInput p = ref Unsafe.Add(ref src, pixel);
                var a = LoadPointwise4(ref p, 0);
                var b = LoadPointwise4(ref p, 4);
                var c = LoadPointwise4(ref p, 8);
                var scale0 = Broadcast(ref w0, i);
                a0 = AddProduct<T>(a0, a, scale0);
                b0 = AddProduct<T>(b0, b, scale0);
                c0 = AddProduct<T>(c0, c, scale0);
                var scale1 = Broadcast(ref w1, i);
                a1 = AddProduct<T>(a1, a, scale1);
                b1 = AddProduct<T>(b1, b, scale1);
                c1 = AddProduct<T>(c1, c, scale1);
                var scale2 = Broadcast(ref w2, i);
                a2 = AddProduct<T>(a2, a, scale2);
                b2 = AddProduct<T>(b2, b, scale2);
                c2 = AddProduct<T>(c2, c, scale2);
                var scale3 = Broadcast(ref w3, i);
                a3 = AddProduct<T>(a3, a, scale3);
                b3 = AddProduct<T>(b3, b, scale3);
                c3 = AddProduct<T>(c3, c, scale3);
            }
            Store12(output[(o * plane + x)..], a0, b0, c0);
            Store12(output[((o + 1) * plane + x)..], a1, b1, c1);
            Store12(output[((o + 2) * plane + x)..], a2, b2, c2);
            Store12(output[((o + 3) * plane + x)..], a3, b3, c3);
        }
    }

    // Four channels by 48 pixels. The 512-bit path only handles complete
    // blocks with pre-expanded weights and keeps the same per-pixel summation.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PointwiseBlock512<TInput>(ref TInput src, ReadOnlySpan<double> rows,
        ReadOnlySpan<float> bias, Span<float> output, int plane, int o, CancellationToken ct, int start = 0) where TInput : unmanaged
    {
        int inputs = rows.Length / 4;
        ref double w = ref MemoryMarshal.GetReference(rows);
        int end = typeof(TInput) == typeof(double) ? start + 48 : plane;
        for (int x = start; x < end; x += 48)
        {
            ct.ThrowIfCancellationRequested();
            var a0 = Vector512.Create(bias.IsEmpty ? 0d : bias[o]);
            var b0 = a0;
            var c0 = a0;
            var d0 = a0;
            var e0 = a0;
            var f0 = a0;
            var a1 = Vector512.Create(bias.IsEmpty ? 0d : bias[o + 1]);
            var b1 = a1;
            var c1 = a1;
            var d1 = a1;
            var e1 = a1;
            var f1 = a1;
            var a2 = Vector512.Create(bias.IsEmpty ? 0d : bias[o + 2]);
            var b2 = a2;
            var c2 = a2;
            var d2 = a2;
            var e2 = a2;
            var f2 = a2;
            var a3 = Vector512.Create(bias.IsEmpty ? 0d : bias[o + 3]);
            var b3 = a3;
            var c3 = a3;
            var d3 = a3;
            var e3 = a3;
            var f3 = a3;
            nint pixel = typeof(TInput) == typeof(double) ? 0 : x;
            for (int i = 0; i < inputs; i++, pixel += typeof(TInput) == typeof(double) ? 48 : plane)
            {
                if ((i & 255) == 255) ct.ThrowIfCancellationRequested();
                ref TInput p = ref Unsafe.Add(ref src, pixel);
                var a = LoadPointwise8(ref p, 0);
                var b = LoadPointwise8(ref p, 8);
                var c = LoadPointwise8(ref p, 16);
                var d = LoadPointwise8(ref p, 24);
                var e = LoadPointwise8(ref p, 32);
                var f = LoadPointwise8(ref p, 40);
                var k0 = Vector512.Create(Unsafe.Add(ref w, i));
                a0 = Avx512F.FusedMultiplyAdd(a, k0, a0);
                b0 = Avx512F.FusedMultiplyAdd(b, k0, b0);
                c0 = Avx512F.FusedMultiplyAdd(c, k0, c0);
                d0 = Avx512F.FusedMultiplyAdd(d, k0, d0);
                e0 = Avx512F.FusedMultiplyAdd(e, k0, e0);
                f0 = Avx512F.FusedMultiplyAdd(f, k0, f0);
                var k1 = Vector512.Create(Unsafe.Add(ref w, inputs + i));
                a1 = Avx512F.FusedMultiplyAdd(a, k1, a1);
                b1 = Avx512F.FusedMultiplyAdd(b, k1, b1);
                c1 = Avx512F.FusedMultiplyAdd(c, k1, c1);
                d1 = Avx512F.FusedMultiplyAdd(d, k1, d1);
                e1 = Avx512F.FusedMultiplyAdd(e, k1, e1);
                f1 = Avx512F.FusedMultiplyAdd(f, k1, f1);
                var k2 = Vector512.Create(Unsafe.Add(ref w, 2 * inputs + i));
                a2 = Avx512F.FusedMultiplyAdd(a, k2, a2);
                b2 = Avx512F.FusedMultiplyAdd(b, k2, b2);
                c2 = Avx512F.FusedMultiplyAdd(c, k2, c2);
                d2 = Avx512F.FusedMultiplyAdd(d, k2, d2);
                e2 = Avx512F.FusedMultiplyAdd(e, k2, e2);
                f2 = Avx512F.FusedMultiplyAdd(f, k2, f2);
                var k3 = Vector512.Create(Unsafe.Add(ref w, 3 * inputs + i));
                a3 = Avx512F.FusedMultiplyAdd(a, k3, a3);
                b3 = Avx512F.FusedMultiplyAdd(b, k3, b3);
                c3 = Avx512F.FusedMultiplyAdd(c, k3, c3);
                d3 = Avx512F.FusedMultiplyAdd(d, k3, d3);
                e3 = Avx512F.FusedMultiplyAdd(e, k3, e3);
                f3 = Avx512F.FusedMultiplyAdd(f, k3, f3);
            }
            Store48(output[(o * plane + x)..], a0, b0, c0, d0, e0, f0);
            Store48(output[((o + 1) * plane + x)..], a1, b1, c1, d1, e1, f1);
            Store48(output[((o + 2) * plane + x)..], a2, b2, c2, d2, e2, f2);
            Store48(output[((o + 3) * plane + x)..], a3, b3, c3, d3, e3, f3);
        }
    }

    private static void Store48(Span<float> output, Vector512<double> a, Vector512<double> b,
        Vector512<double> c, Vector512<double> d, Vector512<double> e, Vector512<double> f)
    {
        Avx512F.ConvertToVector256Single(a).CopyTo(output);
        Avx512F.ConvertToVector256Single(b).CopyTo(output[8..]);
        Avx512F.ConvertToVector256Single(c).CopyTo(output[16..]);
        Avx512F.ConvertToVector256Single(d).CopyTo(output[24..]);
        Avx512F.ConvertToVector256Single(e).CopyTo(output[32..]);
        Avx512F.ConvertToVector256Single(f).CopyTo(output[40..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PointwiseTail<T>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, int tiledOutputs, int tiledPixels,
        CancellationToken ct) where T : struct
    {
        int inputs = input.Length / plane, outputs = output.Length / plane;
        ref float src = ref MemoryMarshal.GetReference(input);
        for (int o = 0; o < outputs; o++)
        {
            double initial = bias.IsEmpty ? 0 : bias[o];
            int x = o < tiledOutputs ? tiledPixels : 0;
            for (; x <= plane - 4; x += 4)
            {
                ct.ThrowIfCancellationRequested();
                var sum = Vector256.Create(initial);
                for (int i = 0; i < inputs; i++)
                {
                    if ((i & 255) == 255) ct.ThrowIfCancellationRequested();
                    sum = AddProduct<T>(sum, LoadFour(ref src, i * plane + x), Vector256.Create((double)weights[o * inputs + i]));
                }
                Avx.ConvertToVector128Single(sum).CopyTo(output[(o * plane + x)..]);
            }
            for (; x < plane; x++)
            {
                double sum = initial;
                for (int i = 0; i < inputs; i++)
                {
                    if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                    sum += (double)input[i * plane + x] * weights[o * inputs + i];
                }
                output[o * plane + x] = (float)sum;
            }
        }
    }

    private static void Store12(Span<float> output, Vector256<double> a, Vector256<double> b, Vector256<double> c)
    {
        Avx.ConvertToVector128Single(a).CopyTo(output);
        Avx.ConvertToVector128Single(b).CopyTo(output[4..]);
        Avx.ConvertToVector128Single(c).CopyTo(output[8..]);
    }

    // Four output channels share the same 16 spatial samples. Keep nearby output
    // tiles together to reuse the weight rows while the input block fits in L2.
    internal static void PointwiseFp32(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, CancellationToken ct)
    {
        if (plane <= 0 || plane % 16 != 0 || input.Length % plane != 0 || output.Length % plane != 0)
            throw new ArgumentException("Invalid FP32 pointwise plane.");
        int inputs = input.Length / plane, outputs = output.Length / plane;
        Validate(input, weights, bias, output, inputs, outputs, 1);
        if (outputs % 4 != 0) throw new ArgumentException("Invalid FP32 pointwise channels.");
        ref float src = ref MemoryMarshal.GetReference(input);
        for (int block = 0; block < plane; block += 128)
        for (int o = 0; o < outputs; o += 4)
        {
            ct.ThrowIfCancellationRequested();
            var rows = weights.Slice(o * inputs, 4 * inputs);
            for (int x = block; x < Math.Min(block + 128, plane); x += 16)
            {
                var a0 = Vector256.Create(bias.IsEmpty ? 0f : bias[o]);
                var a1 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 1]);
                var a2 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 2]);
                var a3 = Vector256.Create(bias.IsEmpty ? 0f : bias[o + 3]);
                var b0 = a0;
                var b1 = a1;
                var b2 = a2;
                var b3 = a3;
                for (int i = 0, p = x; i < inputs; i++, p += plane)
                {
                    var a = Vector256.LoadUnsafe(ref src, (nuint)p);
                    var b = Vector256.LoadUnsafe(ref src, (nuint)(p + 8));
                    var k0 = Vector256.Create(rows[i]);
                    a0 = Fma.MultiplyAdd(a, k0, a0);
                    b0 = Fma.MultiplyAdd(b, k0, b0);
                    var k1 = Vector256.Create(rows[inputs + i]);
                    a1 = Fma.MultiplyAdd(a, k1, a1);
                    b1 = Fma.MultiplyAdd(b, k1, b1);
                    var k2 = Vector256.Create(rows[2 * inputs + i]);
                    a2 = Fma.MultiplyAdd(a, k2, a2);
                    b2 = Fma.MultiplyAdd(b, k2, b2);
                    var k3 = Vector256.Create(rows[3 * inputs + i]);
                    a3 = Fma.MultiplyAdd(a, k3, a3);
                    b3 = Fma.MultiplyAdd(b, k3, b3);
                }
                int pos = o * plane + x;
                a0.CopyTo(output[pos..]);
                b0.CopyTo(output[(pos + 8)..]);
                a1.CopyTo(output[(pos + plane)..]);
                b1.CopyTo(output[(pos + plane + 8)..]);
                a2.CopyTo(output[(pos + plane * 2)..]);
                b2.CopyTo(output[(pos + plane * 2 + 8)..]);
                a3.CopyTo(output[(pos + plane * 3)..]);
                b3.CopyTo(output[(pos + plane * 3 + 8)..]);
            }
        }
    }

    // A width-40 sequence fits in five YMM vectors. Keep two output channels
    // live and share every input load. The final odd channel reuses its own weights.
    internal static void Sequence40(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int taps, CancellationToken ct)
    {
        int inputs = input.Length / 40, outputs = output.Length / 40;
        if (taps is not (1 or 3) || input.Length % 40 != 0 || output.Length % 40 != 0)
            throw new ArgumentException("Invalid sequence dimensions.");
        Validate(input, weights, bias, output, inputs, outputs, taps);
        ref float source = ref MemoryMarshal.GetReference(input);
        ref float w = ref MemoryMarshal.GetReference(weights);
        for (int o = 0; o < outputs; o += 2)
        {
            int next = Math.Min(o + 1, outputs - 1);
            var a0 = Vector256.Create(bias.IsEmpty ? 0f : bias[o]);
            var b0 = Vector256.Create(bias.IsEmpty ? 0f : bias[next]);
            var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0;
            var b1 = b0; var b2 = b0; var b3 = b0; var b4 = b0;
            ref float wa = ref Unsafe.Add(ref w, o * inputs * taps);
            ref float wb = ref Unsafe.Add(ref w, next * inputs * taps);
            for (int c = 0; c < inputs; c++)
            {
                if ((c & 127) == 0) ct.ThrowIfCancellationRequested();
                ref float x = ref Unsafe.Add(ref source, c * 40);
                for (int t = 0; t < taps; t++)
                {
                    int offset = t - taps / 2;
                    var sa = Vector256.Create(Unsafe.Add(ref wa, c * taps + t));
                    var sb = Vector256.Create(Unsafe.Add(ref wb, c * taps + t));
                    // Blend back the missing tap, including for non-finite weights.
                    if (offset < 0)
                    {
                        var left = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref x), Vector256.Create(0,0,1,2,3,4,5,6));
                        a0 = Avx.Blend(Fma.MultiplyAdd(left, sa, a0), a0, 1);
                        b0 = Avx.Blend(Fma.MultiplyAdd(left, sb, b0), b0, 1);
                    }
                    else
                    {
                        var first = Vector256.LoadUnsafe(ref x, (nuint)offset);
                        a0 = Fma.MultiplyAdd(first, sa, a0);
                        b0 = Fma.MultiplyAdd(first, sb, b0);
                    }
                    var v1 = Vector256.LoadUnsafe(ref x, (nuint)(8 + offset));
                    a1 = Fma.MultiplyAdd(v1, sa, a1);
                    b1 = Fma.MultiplyAdd(v1, sb, b1);
                    var v2 = Vector256.LoadUnsafe(ref x, (nuint)(16 + offset));
                    a2 = Fma.MultiplyAdd(v2, sa, a2);
                    b2 = Fma.MultiplyAdd(v2, sb, b2);
                    var v3 = Vector256.LoadUnsafe(ref x, (nuint)(24 + offset));
                    a3 = Fma.MultiplyAdd(v3, sa, a3);
                    b3 = Fma.MultiplyAdd(v3, sb, b3);
                    if (offset > 0)
                    {
                        var right = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref x, 32), Vector256.Create(1,2,3,4,5,6,7,7));
                        a4 = Avx.Blend(Fma.MultiplyAdd(right, sa, a4), a4, 128);
                        b4 = Avx.Blend(Fma.MultiplyAdd(right, sb, b4), b4, 128);
                    }
                    else
                    {
                        var last = Vector256.LoadUnsafe(ref x, (nuint)(32 + offset));
                        a4 = Fma.MultiplyAdd(last, sa, a4);
                        b4 = Fma.MultiplyAdd(last, sb, b4);
                    }
                }
            }
            var row = output.Slice(o * 40, 40);
            a0.CopyTo(row); a1.CopyTo(row[8..]); a2.CopyTo(row[16..]); a3.CopyTo(row[24..]); a4.CopyTo(row[32..]);
            if (next == o) break;
            row = output.Slice(next * 40, 40);
            b0.CopyTo(row); b1.CopyTo(row[8..]); b2.CopyTo(row[16..]); b3.CopyTo(row[24..]); b4.CopyTo(row[32..]);
        }
        ct.ThrowIfCancellationRequested();
    }

    // Ten independent double vectors cover one full row. Shift the two edge
    // loads in registers and preserve the accumulator for the missing tap.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Horizontal40<T>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int height, int inputs, int outputs, CancellationToken ct)
        where T : struct
    {
        ref float source = ref MemoryMarshal.GetReference(input);
        int plane = 40 * height;
        for (int o = 0; o < outputs; o++)
        for (int row = 0; row < height; row++)
        {
            var a0 = Vector256.Create(bias.IsEmpty ? 0d : bias[o]);
            var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0;
            var a5 = a0; var a6 = a0; var a7 = a0; var a8 = a0; var a9 = a0;
            for (int c = 0; c < inputs; c++)
            {
                if ((c & 127) == 0) ct.ThrowIfCancellationRequested();
                ref float x = ref Unsafe.Add(ref source, c * plane + row * 40);
                for (int tap = 0; tap < 3; tap++)
                {
                    var scale = Vector256.Create((double)weights[(o * inputs + c) * 3 + tap]);
                    int offset = tap - 1;
                    if (tap == 0)
                    {
                        var left = Sse2.ShiftLeftLogical128BitLane(Vector128.LoadUnsafe(ref x).AsByte(), 4).AsSingle();
                        a0 = Avx.Blend(AddProduct<T>(a0, Avx.ConvertToVector256Double(left), scale), a0, 1);
                    }
                    else a0 = AddProduct<T>(a0, LoadFour(ref x, offset), scale);
                    a1 = AddProduct<T>(a1, LoadFour(ref x, offset + 4), scale);
                    a2 = AddProduct<T>(a2, LoadFour(ref x, offset + 8), scale);
                    a3 = AddProduct<T>(a3, LoadFour(ref x, offset + 12), scale);
                    a4 = AddProduct<T>(a4, LoadFour(ref x, offset + 16), scale);
                    a5 = AddProduct<T>(a5, LoadFour(ref x, offset + 20), scale);
                    a6 = AddProduct<T>(a6, LoadFour(ref x, offset + 24), scale);
                    a7 = AddProduct<T>(a7, LoadFour(ref x, offset + 28), scale);
                    a8 = AddProduct<T>(a8, LoadFour(ref x, offset + 32), scale);
                    if (tap == 2)
                    {
                        var right = Sse2.ShiftRightLogical128BitLane(Vector128.LoadUnsafe(ref x, 36).AsByte(), 4).AsSingle();
                        a9 = Avx.Blend(AddProduct<T>(a9, Avx.ConvertToVector256Double(right), scale), a9, 8);
                    }
                    else a9 = AddProduct<T>(a9, LoadFour(ref x, offset + 36), scale);
                }
            }
            var y = output.Slice(o * plane + row * 40, 40);
            Store12(y, a0, a1, a2);
            Store12(y[12..], a3, a4, a5);
            Store12(y[24..], a6, a7, a8);
            Avx.ConvertToVector128Single(a9).CopyTo(y[36..]);
        }
        ct.ThrowIfCancellationRequested();
    }

    private readonly struct MaskEdges;
    private readonly struct Width80;
    private readonly struct Width56;
    private readonly struct Width40;

    // Called after the grouped Conv shape and overlap checks. Compare every
    // row of every channel once. A run of r+1 identical inputs gives r-4
    // redundant outputs: two columns at each end still see other samples.
    internal static void Depthwise5x5(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int height, int outputHeight,
        int strideY, CancellationToken ct)
    {
        int repeated = RepeatedColumns(input, 80, height, 1, out int first, ct);
        int gap = first + 2;
        int channels = weights.Length / 25;
        for (int channel = 0; channel < channels; channel++)
        {
            var x = input.Slice(channel * height * 80, height * 80);
            var w = weights.Slice(channel * 25, 25);
            var y = output.Slice(channel * outputHeight * 80, outputHeight * 80);
            float initial = bias.IsEmpty ? 0f : bias[channel];
            // Multiplying padded zeros by finite weights only adds signed
            // zeros. Keep explicit edge masks when this could change a sum.
            if (!float.IsFinite(initial) || BitConverter.SingleToInt32Bits(initial) == int.MinValue || !Finite25(w))
                Depthwise80<Fused, MaskEdges>(x, w, initial, y, height, strideY, ct);
            else if (repeated >= 44)
                Depthwise80<Fused, Width40>(x, w, initial, y, height, strideY, ct, gap);
            else if (repeated >= 28)
                Depthwise80<Fused, Width56>(x, w, initial, y, height, strideY, ct, gap);
            else
                Depthwise80<Fused, Width80>(x, w, initial, y, height, strideY, ct);
        }
    }

    private static bool Finite25(ReadOnlySpan<float> weights)
    {
        var limit = Vector256.Create(float.PositiveInfinity);
        for (int i = 0; i < 24; i += 8)
            if (!Vector256.LessThanAll(Vector256.Abs(Vector256.Create(weights.Slice(i, 8))), limit))
                return false;
        return float.IsFinite(weights[24]);
    }

    // One group of a 5x5 depthwise convolution. The JIT specializes this loop
    // for two 40-pixel blocks, two 28-pixel blocks or one 40-pixel block.
    // The masked variant also handles exceptional weights and signed zero.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Depthwise80<T, TWidth>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        double initial, Span<float> output, int height, int strideY, CancellationToken ct, int gap = 0)
        where T : struct where TWidth : struct
    {
        int width = typeof(TWidth) == typeof(Width40) ? 40 : typeof(TWidth) == typeof(Width56) ? 56 : 80;
        int block = width == 56 ? 28 : 40;
        int skip = 80 - width;
        const int pitch = 84;
        Span<double> ring = stackalloc double[5 * pitch];
        ring.Clear();
        ref double cache = ref MemoryMarshal.GetReference(ring);
        ref float source = ref MemoryMarshal.GetReference(input);
        int loaded = 0;
        for (int y = 0; y < output.Length / 80; y++)
        {
            ct.ThrowIfCancellationRequested();
            int top = y * strideY - 2;
            int end = Math.Min(height, top + 5);
            for (; loaded < end; loaded++)
            {
                int start = loaded % 5 * pitch + 2;
                // The five retained samples around gap - 1 are identical.
                // Moving the cut back by up to three samples keeps the same
                // compact row and lets both loops convert four at a time.
                int split = gap & ~3;
                for (int x = 0; x < split; x += 4)
                    LoadFour(ref source, loaded * 80 + x).StoreUnsafe(ref cache, (nuint)(start + x));
                for (int x = split; x < width; x += 4)
                    LoadFour(ref source, loaded * 80 + x + skip).StoreUnsafe(ref cache, (nuint)(start + x));
            }
            for (int half = 0; half < width; half += block)
            {
                var a0 = Vector256.Create(initial);
                var a1 = a0; var a2 = a0; var a3 = a0; var a4 = a0;
                var a5 = a0; var a6 = a0; var a7 = a0; var a8 = a0; var a9 = a0;
                for (int row = Math.Max(0, top); row < end; row++)
                {
                    ref double line = ref Unsafe.Add(ref cache, row % 5 * pitch + half);
                    int k = (row - top) * 5;
                    for (int dx = 0; dx < 5; dx++)
                    {
                        ref double p = ref Unsafe.Add(ref line, dx);
                        var w = Vector256.Create((double)weights[k + dx]);
                        var left = AddProduct<T>(a0, Vector256.LoadUnsafe(ref p), w);
                        a0 = typeof(TWidth) == typeof(MaskEdges) && half == 0 && dx < 2
                            ? (dx == 0 ? Avx.Blend(left, a0, 3) : Avx.Blend(left, a0, 1)) : left;
                        a1 = AddProduct<T>(a1, Vector256.LoadUnsafe(ref p, 4), w);
                        a2 = AddProduct<T>(a2, Vector256.LoadUnsafe(ref p, 8), w);
                        a3 = AddProduct<T>(a3, Vector256.LoadUnsafe(ref p, 12), w);
                        a4 = AddProduct<T>(a4, Vector256.LoadUnsafe(ref p, 16), w);
                        a5 = AddProduct<T>(a5, Vector256.LoadUnsafe(ref p, 20), w);
                        a6 = AddProduct<T>(a6, Vector256.LoadUnsafe(ref p, 24), w);
                        if (block == 40)
                        {
                            a7 = AddProduct<T>(a7, Vector256.LoadUnsafe(ref p, 28), w);
                            a8 = AddProduct<T>(a8, Vector256.LoadUnsafe(ref p, 32), w);
                            var right = AddProduct<T>(a9, Vector256.LoadUnsafe(ref p, 36), w);
                            a9 = typeof(TWidth) == typeof(MaskEdges) && half == 40 && dx > 2
                                ? (dx == 4 ? Avx.Blend(right, a9, 12) : Avx.Blend(right, a9, 8)) : right;
                        }
                    }
                }
                var dst = output.Slice(y * 80 + half, block);
                Store12(dst, a0, a1, a2);
                Store12(dst[12..], a3, a4, a5);
                Avx.ConvertToVector128Single(a6).CopyTo(dst[24..]);
                if (block == 40) Store12(dst[28..], a7, a8, a9);
            }
            if (skip != 0)
            {
                var row = output.Slice(y * 80, 80);
                row.Slice(gap, width - gap).CopyTo(row[(gap + skip)..]);
                row.Slice(gap, skip).Fill(row[gap - 1]);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    /// <summary>Unit dilation with stride 1 or 2. Output dimensions determine
    /// trailing padding. Samples outside the input are omitted from the sum.</summary>
    public static void Spatial(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int height, int width, int outputHeight, int outputWidth,
        int kernelHeight, int kernelWidth, int strideY, int strideX, int padTop, int padLeft,
        CancellationToken ct = default, bool useFma = true)
    {
        if (useFma && Fma.IsSupported)
            Spatial<Fused>(input, weights, bias, output, height, width, outputHeight, outputWidth,
                kernelHeight, kernelWidth, strideY, strideX, padTop, padLeft, ct);
        else
            Spatial<Separate>(input, weights, bias, output, height, width, outputHeight, outputWidth,
                kernelHeight, kernelWidth, strideY, strideX, padTop, padLeft, ct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Spatial<T>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int height, int width, int outputHeight, int outputWidth,
        int kernelHeight, int kernelWidth, int strideY, int strideX, int padTop, int padLeft,
        CancellationToken ct) where T : struct
    {
        if (height <= 0 || width <= 0 || outputHeight <= 0 || outputWidth <= 0 ||
            kernelHeight is not (1 or 2 or 3 or 5 or 7) || kernelWidth is not (2 or 3 or 5 or 7) ||
            strideX is not (1 or 2) || strideY is not (1 or 2) || padTop < 0 || padLeft < 0)
            throw new ArgumentException("Unsupported spatial convolution geometry.");
        int plane = checked(height * width), area = checked(outputHeight * outputWidth);
        if (input.Length % plane != 0 || output.Length % area != 0)
            throw new ArgumentException("Convolution plane mismatch.");
        int inputs = input.Length / plane, outputs = output.Length / area;
        int kernelSize = kernelHeight * kernelWidth;
        Validate(input, weights, bias, output, inputs, outputs, kernelSize);
        ct.ThrowIfCancellationRequested();

        if (inputs == 1 && outputs == 1 && kernelHeight == 5 && kernelWidth == 5 &&
            width == 80 && outputWidth == 80 && strideX == 1 && padLeft == 2 && padTop == 2)
        {
            Depthwise80<T, MaskEdges>(input, weights, bias.IsEmpty ? 0d : bias[0], output, height, strideY, ct);
            return;
        }

        if (kernelHeight == 1 && kernelWidth == 3 && height == outputHeight && width == 40 &&
            outputWidth == width && strideY == 1 && strideX == 1 && padTop == 0 && padLeft == 1)
        {
            Horizontal40<T>(input, weights, bias, output, height, inputs, outputs, ct);
            return;
        }

        // Interior positions see every horizontal tap. Use long arithmetic for
        // padded coordinates, converting only valid input offsets back to int.
        int left = (int)Math.Min(outputWidth, ((long)padLeft + strideX - 1) / strideX);
        long last = (long)width + padLeft - kernelWidth;
        int right = last < 0 ? 0 : (int)Math.Min(outputWidth, last / strideX + 1);
        if (right - left < 16) left = right = 0;
        ref float src = ref MemoryMarshal.GetReference(input);
        for (int o = 0; o < outputs; o++)
        {
            double initial = bias.IsEmpty ? 0 : bias[o];
            int firstWeight = o * inputs * kernelSize;
            for (int y = 0; y < outputHeight; y++)
            {
                ct.ThrowIfCancellationRequested();
                long top = (long)y * strideY - padTop;
                int firstKy = (int)Math.Clamp(-top, 0, kernelHeight);
                int endKy = (int)Math.Clamp(height - top, 0, kernelHeight);
                Span<float> row = output.Slice(o * area + y * outputWidth, outputWidth);
                if (endKy <= firstKy)
                {
                    row.Fill((float)initial);
                    continue;
                }
                int startRow = (int)(top + firstKy) * width;
                int rowWeights = firstWeight + firstKy * kernelWidth;
                int taps = (endKy - firstKy) * kernelWidth;
                for (int x = left; x < right;)
                {
                    // Overlap the final interior tile instead of scalarizing a tail.
                    // The destination is disjoint and both tiles compute identical sums.
                    x = Math.Min(x, right - 16);
                    int offset = startRow + (int)((long)x * strideX - padLeft);
                    var a = Vector256.Create(initial);
                    var b = a;
                    var c = a;
                    var d = a;
                    for (int i = 0; i < inputs; i++)
                    {
                        if ((i & 63) == 0) ct.ThrowIfCancellationRequested();
                        int pos = i * plane + offset;
                        int k = rowWeights + i * kernelSize;
                        for (int j = 0; j < taps; j += kernelWidth, pos += width)
                        {
                            for (int dx = 0; dx < kernelWidth; dx++)
                            {
                                var scale = Avx.ConvertToVector256Double(Vector128.Create(weights[k + j + dx]));
                                int index = pos + dx;
                                if (strideX == 1)
                                {
                                    a = AddProduct<T>(a, LoadFour(ref src, index), scale);
                                    b = AddProduct<T>(b, LoadFour(ref src, index + 4), scale);
                                    c = AddProduct<T>(c, LoadFour(ref src, index + 8), scale);
                                    d = AddProduct<T>(d, LoadFour(ref src, index + 12), scale);
                                }
                                else
                                {
                                    var lo = EvenEight(ref src, index);
                                    var hi = EvenEight(ref src, index + 16);
                                    a = AddProduct<T>(a, Avx.ConvertToVector256Double(lo.GetLower()), scale);
                                    b = AddProduct<T>(b, Avx.ConvertToVector256Double(lo.GetUpper()), scale);
                                    c = AddProduct<T>(c, Avx.ConvertToVector256Double(hi.GetLower()), scale);
                                    d = AddProduct<T>(d, Avx.ConvertToVector256Double(hi.GetUpper()), scale);
                                }
                            }
                        }
                    }
                    Store12(row[x..], a, b, c);
                    Avx.ConvertToVector128Single(d).CopyTo(row[(x + 12)..]);
                    x += 16;
                }
                // Only the boundary columns (or narrow rows) need horizontal clipping.
                for (int x = 0; x < outputWidth; x++)
                {
                    if (x == left)
                    {
                        x = right;
                        if (x == outputWidth) break;
                    }
                    long origin = (long)x * strideX - padLeft;
                    int firstKx = (int)Math.Clamp(-origin, 0, kernelWidth);
                    int endKx = (int)Math.Clamp(width - origin, 0, kernelWidth);
                    if (endKx <= firstKx)
                    {
                        if ((x & 255) == 0) ct.ThrowIfCancellationRequested();
                        row[x] = (float)initial;
                        continue;
                    }
                    double sum = initial;
                    for (int i = 0; i < inputs; i++)
                    {
                        if ((i & 63) == 0) ct.ThrowIfCancellationRequested();
                        int pos = i * plane + startRow + (int)origin;
                        int k = rowWeights + i * kernelSize;
                        for (int j = 0; j < taps; j += kernelWidth, pos += width)
                        for (int dx = firstKx; dx < endKx; dx++)
                            sum += (double)input[pos + dx] * weights[k + j + dx];
                    }
                    row[x] = (float)sum;
                }
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvenEight(ref float source, int index)
    {
        // Exactly 15 inputs cover eight stride-two outputs. Overlap by one so
        // the last load never crosses the right edge of the validated window.
        var a = Vector256.LoadUnsafe(ref source, (nuint)index);
        var b = Vector256.LoadUnsafe(ref source, (nuint)(index + 7));
        var pairs = Avx.Shuffle(a, b, 0xD8); // 0 2 8 10 | 4 6 12 14
        return Avx2.Permute4x64(pairs.AsDouble(), 0xD8).AsSingle();
    }
}
