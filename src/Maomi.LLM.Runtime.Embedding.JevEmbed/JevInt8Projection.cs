using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// One activation buffer per exclusive session. Prepacked FFN weights are shared by the model.
internal sealed class JevInt8Projection(CpuScheduler scheduler) : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    internal const int Group = 128;
    internal const int Column = Group + 4, Activation = Group + 8;
    private bool _fold;

    // Allow for matrix headers, slot references and alignment in addition to the payload.
    internal static ulong ResidentBytes(JevEmbedSpec spec) =>
        checked((ulong)spec.Int8MatrixCount * (ulong)spec.Int8MatrixBytes + 16 * 1024);

    internal static bool Supported(CpuKernelDispatch cpu)
    {
#if NET10_0_OR_GREATER
        return cpu.UsesFp32Fma && cpu.Mode == CpuKernelMode.Avx2 &&
            Avx2.IsSupported && Fma.IsSupported && AvxVnni.IsSupported;
#else
        return false;
#endif
    }

    internal static void Pack(ReadOnlySpan<float> weights, Span<byte> packed, int width, CancellationToken ct)
    {
        if (width <= 0 || width % Group != 0 || weights.Length % width != 0 || weights.Length / width % 16 != 0 ||
            packed.Length != weights.Length / Group * (long)Column || MemoryMarshal.AsBytes(weights).Overlaps(packed))
            throw new ArgumentException("Bad panel dimensions");
        Span<byte> temp = stackalloc byte[Group * 8];
        for (int col = 0; col < weights.Length / width; col += 16)
        {
            ct.ThrowIfCancellationRequested();
            for (int k = 0; k < width; k += Group)
            {
                var panel = packed.Slice((col * width / Group + k / Group * 16) * Column, 16 * Column);
                for (int half = 0; half < 16; half += 8)
                {
                    for (int lane = 0; lane < 8; lane++)
                    {
                        int c = half + lane;
                        float scale = Quantize(weights.Slice((col + c) * width + k, Group), temp[(lane * Group)..], false, out _);
                        MemoryMarshal.Write(panel[(Group * 16 + c * 4)..], in scale);
                    }
                    // Transpose opaque four-byte words. The AVX shuffles do no FP arithmetic.
                    var words = MemoryMarshal.Cast<byte, float>(temp);
                    var target = MemoryMarshal.Cast<byte, float>(panel);
                    for (int j = 0; j < Group / 4; j += 8)
                        PackedProjection.Transpose(words[j..], Group / 4, target[(16 * j + half)..]);
                }
            }
        }
    }

    // VNNI takes unsigned weights and signed activations. Shift only the weights.
    internal static float Quantize(ReadOnlySpan<float> src, Span<byte> target, bool activation, out int correction)
    {
        if (src.Length != Group || target.Length < Group) throw new ArgumentException("Bad group");
        Vector256<int> max = default;
        for (int i = 0; i < Group; i += 8)
            max = Avx2.Max(max, Vector256.Abs(Vector256.Create(src[i..])).AsInt32());
        var m = Sse41.Max(max.GetLower(), max.GetUpper());
        m = Sse41.Max(m, Sse2.Shuffle(m, 0x4e));
        m = Sse41.Max(m, Sse2.Shuffle(m, 0xb1));
        float magnitude = m.AsSingle().ToScalar();
        if (!float.IsFinite(magnitude)) throw new ArithmeticException("Invalid INT8 input");
        correction = 0;
        float scale = magnitude / 127f;
        if (scale == 0)
        {
            target[..Group].Fill(activation ? (byte)0 : (byte)128);
            return 0;
        }
        var d = Vector256.Create(scale);
        Vector256<int> sum = default;
        for (int i = 0; i < Group; i += 32)
        {
            var a = Avx2.PackSignedSaturate(Convert(src[i..], d), Convert(src[(i+8)..], d));
            var b = Avx2.PackSignedSaturate(Convert(src[(i+16)..], d), Convert(src[(i+24)..], d));
            var bytes = Avx2.PackSignedSaturate(a, b);
            if (activation)
            {
#if NET10_0_OR_GREATER
                sum = AvxVnni.MultiplyWideningAndAdd(sum, Vector256.Create((byte)1), bytes);
#else
                throw new PlatformNotSupportedException();
#endif
            }
            else
                bytes = Avx2.Xor(bytes, Vector256.Create(sbyte.MinValue));
            Avx2.PermuteVar8x32(bytes.AsInt32(), Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7))
                .AsByte().CopyTo(target[i..]);
        }
        if (activation) correction = -128 * Vector256.Sum(sum);
        return scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Convert(ReadOnlySpan<float> s, Vector256<float> d) =>
        Avx2.Max(Avx.ConvertToVector256Int32(Vector256.Create(s) / d), Vector256.Create(-127));

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        Span<byte> scratch, int rows, int width, int columns, bool fold, CancellationToken ct) =>
        Project(weights, input, output, scratch, rows, width, columns, fold, ct, default);

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        Span<byte> scratch, int rows, int width, int columns, bool fold, CancellationToken ct,
        ReadOnlySpan<byte> upWeights)
    {
        if (rows is < 1 or > 1024 || width is not (896 or 1024 or 3072 or 4864) || columns < 16 || columns % 16 != 0 ||
            weights.Length != width / Group * (long)Column * columns || input.Length != rows * width ||
            output.Length != rows * (long)columns || input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Bad INT8 dimensions");
        if (!upWeights.IsEmpty && (fold || upWeights.Length != weights.Length || upWeights.Overlaps(scratch) ||
            upWeights.Overlaps(MemoryMarshal.AsBytes(output))))
            throw new ArgumentException("Invalid paired INT8 projection", nameof(upWeights));
        int groups = width / Group;
        int bytes = rows * groups * Activation;
        if (scratch.Length < bytes || weights.Overlaps(scratch) || MemoryMarshal.AsBytes(input).Overlaps(scratch) ||
            MemoryMarshal.AsBytes(output).Overlaps(scratch))
            throw new ArgumentException("Invalid INT8 workspace", nameof(scratch));
        var data = scratch[..bytes];
        for (int i = 0; i < rows * groups; i++)
        {
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            var dest = data.Slice(i * Activation, Activation);
            float scale = Quantize(input.Slice(i * Group, Group), dest, true, out int bias);
            MemoryMarshal.Write(dest[Group..], in scale);
            MemoryMarshal.Write(dest[(Group + 4)..], in bias);
        }

        // Gate and up consume the same normalized rows. Finish all gate workers
        // before reusing the quantized input and folding SiLU in place.
        var packed = MemoryMarshal.Cast<byte, float>(data);
        ProjectPacked(weights, packed, output, rows, groups, columns, fold, ct);
        if (!upWeights.IsEmpty)
            ProjectPacked(upWeights, packed, output, rows, groups, columns, true, ct);
    }

    private void ProjectPacked(ReadOnlySpan<byte> weights, ReadOnlySpan<float> packed, Span<float> output,
        int rows, int groups, int columns, bool fold, CancellationToken ct)
    {
        _fold = fold;
        if (!TryRun(weights, packed, output, rows, groups * Column, ct, minimumMacs: 1024 * 1024))
            ProjectColumns(weights, packed, output, rows, columns, columns, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        int groups = input.Length * 4 / rows / Activation;
        if (groups < 1 || groups > 4864 / Group || count < 16 || count % 16 != 0 || stride < count ||
            weights.Length != groups * (long)Column * count || input.Length * 4L != rows * groups * Activation ||
            output.Length < (rows - 1L) * stride + count) throw new ArgumentException("Bad INT8 slice");
        // Keep a long down-projection input block within 606 KiB. The other
        // projections have much smaller inputs and can reuse the whole panel.
        int tile = rows >= 512 && groups >= 24 ? 120 : rows;
        for (int start = 0; start < rows; start += tile)
        {
            int n = Math.Min(tile, rows - start);
            var data = MemoryMarshal.AsBytes(input).Slice(start * groups * Activation, n * groups * Activation);
            for (int c = 0; c < count; c += 16)
                Multiply(weights[(c * groups * Column)..], data, output[(start * stride + c)..],
                    n, stride, groups, _fold, ct);
        }
    }

    // VPDPBUSD multiplies unsigned weights by signed inputs. The group bias cancels
    // the weight shift. The largest intermediate is below 128 * 255 * 127.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Multiply(ReadOnlySpan<byte> weights, ReadOnlySpan<byte> inputs, Span<float> output,
        int rows, int stride, int groups, bool fold, CancellationToken ct)
    {
        int pitch = groups * Activation;
        fixed (byte* matrix = weights, data = inputs)
        fixed (float* dst = output)
        for (int r = 0; r < rows; r += 6)
        {
            ct.ThrowIfCancellationRequested();
            byte* a = data + r * pitch;
            byte* b = r + 1 < rows ? a + pitch : a;
            byte* c = r + 2 < rows ? b + pitch : a;
            byte* d = r + 3 < rows ? a + 3 * pitch : a;
            byte* e = r + 4 < rows ? a + 4 * pitch : a;
            byte* f = r + 5 < rows ? a + 5 * pitch : a;
            Vector256<float> lo0 = default, hi0 = default, lo1 = default, hi1 = default, lo2 = default, hi2 = default;
            Vector256<float> lo3 = default, hi3 = default;
            Vector256<float> lo4 = default, hi4 = default;
            Vector256<float> lo5 = default, hi5 = default;
            for (int g = 0; g < groups; g++)
            {
                byte* panel = matrix + g * Column * 16;
                var x0 = Vector256.Create(*(int*)(a + Group + 4));
                var x1 = Vector256.Create(*(int*)(b + Group + 4));
                var x2 = Vector256.Create(*(int*)(c + Group + 4));
                var x3 = Vector256.Create(*(int*)(d + Group + 4));
                var x4 = Vector256.Create(*(int*)(e + Group + 4));
                var x5 = Vector256.Create(*(int*)(f + Group + 4));
                var y0 = x0;
                var y1 = x1;
                var y2 = x2;
                var y3 = x3;
                var y4 = x4;
                var y5 = x5;
                for (int j = 0; j < Group; j += 4)
                {
                    var low = Avx.LoadVector256(panel + j * 16);
                    var high = Avx.LoadVector256(panel + j * 16 + 32);
                    Dot(a + j, low, high, ref x0, ref y0);
                    Dot(b + j, low, high, ref x1, ref y1);
                    Dot(c + j, low, high, ref x2, ref y2);
                    Dot(d + j, low, high, ref x3, ref y3);
                    Dot(e + j, low, high, ref x4, ref y4);
                    Dot(f + j, low, high, ref x5, ref y5);
                }
                var s = Avx.LoadVector256((float*)(panel + Group * 16));
                var t = Avx.LoadVector256((float*)(panel + Group * 16 + 32));
                Add(a, s, t, x0, y0, ref lo0, ref hi0);
                Add(b, s, t, x1, y1, ref lo1, ref hi1);
                Add(c, s, t, x2, y2, ref lo2, ref hi2);
                Add(d, s, t, x3, y3, ref lo3, ref hi3);
                Add(e, s, t, x4, y4, ref lo4, ref hi4);
                Add(f, s, t, x5, y5, ref lo5, ref hi5);
                a += Activation;
                b += Activation;
                c += Activation;
                d += Activation;
                e += Activation;
                f += Activation;
            }
            float* target = dst + r * stride;
            Write(target, lo0, hi0, fold);
            if (r + 1 < rows) Write(target + stride, lo1, hi1, fold);
            if (r + 2 < rows) Write(target + stride * 2, lo2, hi2, fold);
            if (r + 3 < rows) Write(target + stride * 3, lo3, hi3, fold);
            if (r + 4 < rows) Write(target + stride * 4, lo4, hi4, fold);
            if (r + 5 < rows) Write(target + stride * 5, lo5, hi5, fold);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Dot(byte* input, Vector256<byte> low, Vector256<byte> high,
        ref Vector256<int> x, ref Vector256<int> y)
    {
#if NET10_0_OR_GREATER
        var v = Vector256.Create(*(int*)input).AsSByte();
        x = AvxVnni.MultiplyWideningAndAdd(x, low, v);
        y = AvxVnni.MultiplyWideningAndAdd(y, high, v);
#else
        throw new PlatformNotSupportedException();
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Add(byte* input, Vector256<float> s, Vector256<float> t,
        Vector256<int> x, Vector256<int> y, ref Vector256<float> lo, ref Vector256<float> hi)
    {
        var scale = Vector256.Create(*(float*)(input + Group));
        lo = Fma.MultiplyAdd(Avx.ConvertToVector256Single(x) * scale, s, lo);
        hi = Fma.MultiplyAdd(Avx.ConvertToVector256Single(y) * scale, t, hi);
    }

    private static unsafe void Write(float* output, Vector256<float> a, Vector256<float> b, bool fold)
    {
        if (fold)
        {
            a *= Silu(Avx.LoadVector256(output));
            b *= Silu(Avx.LoadVector256(output + 8));
        }
        Avx.Store(output, a);
        Avx.Store(output + 8, b);
    }

    private static Vector256<float> Silu(Vector256<float> x)
    {
        var exp = BertFloatMath.ExpNegative(-Vector256.Abs(x));
        return x * (Avx.BlendVariable(Vector256<float>.One, exp, x) / (Vector256<float>.One + exp));
    }
}
