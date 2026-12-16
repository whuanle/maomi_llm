using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Kernels.X86;

/// <summary>Direct NCHW convolution of one batch element and group. Weights are OIHW.
/// Callers select this path when AVX2 is available. No input packing or heap scratch.</summary>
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
        ReadOnlySpan<float> bias, Span<float> output, int plane, CancellationToken ct = default, bool useFma = true)
    {
        if (useFma && Fma.IsSupported)
            Pointwise<Fused>(input, weights, bias, output, plane, ct);
        else
            Pointwise<Separate>(input, weights, bias, output, plane, ct);
    }

    private static void Pointwise<T>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, int plane, CancellationToken ct) where T : struct
    {
        if (plane <= 0 || input.Length % plane != 0 || output.Length % plane != 0)
            throw new ArgumentException("Convolution plane mismatch.");
        int inputs = input.Length / plane, outputs = output.Length / plane;
        Validate(input, weights, bias, output, inputs, outputs, 1);
        ct.ThrowIfCancellationRequested();
        ref float src = ref MemoryMarshal.GetReference(input);
        ref float w = ref MemoryMarshal.GetReference(weights);

        // Four output channels share the same three widened input vectors. Each
        // accumulator belongs to four adjacent pixels and is rounded only on store.
        int tiledOutputs = outputs / 4 * 4;
        int tiledPixels = plane / 12 * 12;
        for (int o = 0; o < tiledOutputs; o += 4)
        {
            ref float w0 = ref Unsafe.Add(ref w, o * inputs);
            ref float w1 = ref Unsafe.Add(ref w0, inputs);
            ref float w2 = ref Unsafe.Add(ref w1, inputs);
            ref float w3 = ref Unsafe.Add(ref w2, inputs);
            for (int x = 0; x < tiledPixels; x += 12)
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
                int pixel = x;
                for (int i = 0; i < inputs; i++, pixel += plane)
                {
                    if ((i & 255) == 255) ct.ThrowIfCancellationRequested();
                    var a = LoadFour(ref src, pixel);
                    var b = LoadFour(ref src, pixel + 4);
                    var c = LoadFour(ref src, pixel + 8);
                    var scale0 = Avx.ConvertToVector256Double(Vector128.Create(Unsafe.Add(ref w0, i)));
                    a0 = AddProduct<T>(a0, a, scale0);
                    b0 = AddProduct<T>(b0, b, scale0);
                    c0 = AddProduct<T>(c0, c, scale0);
                    var scale1 = Avx.ConvertToVector256Double(Vector128.Create(Unsafe.Add(ref w1, i)));
                    a1 = AddProduct<T>(a1, a, scale1);
                    b1 = AddProduct<T>(b1, b, scale1);
                    c1 = AddProduct<T>(c1, c, scale1);
                    var scale2 = Avx.ConvertToVector256Double(Vector128.Create(Unsafe.Add(ref w2, i)));
                    a2 = AddProduct<T>(a2, a, scale2);
                    b2 = AddProduct<T>(b2, b, scale2);
                    c2 = AddProduct<T>(c2, c, scale2);
                    var scale3 = Avx.ConvertToVector256Double(Vector128.Create(Unsafe.Add(ref w3, i)));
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
        if (tiledPixels != plane || tiledOutputs != outputs)
        {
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
        ct.ThrowIfCancellationRequested();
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
