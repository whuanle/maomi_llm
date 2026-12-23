using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

internal sealed class JevOsInt8Projection(CpuScheduler scheduler, CpuKernelDispatch kernels)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private const int PanelBytes = JevOsQ4Packing.GroupBytes;
    private bool _foldGate;

    internal static bool Supported(CpuKernelDispatch cpu)
    {
#if NET10_0_OR_GREATER
        return cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported && AvxVnni.IsSupported;
#else
        return false;
#endif
    }

    internal static void RequireSupport(CpuKernelDispatch cpu)
    {
        if (!Supported(cpu)) throw new PlatformNotSupportedException("JevOS Q4 with INT8 activations requires .NET 10+, AVX-VNNI, AVX2 and FMA.");
    }

    // The dispatcher pins float spans. The encoded rows occupy ten float slots
    // per 32 channels and are only read as bytes by the compute kernel.
    internal static ReadOnlySpan<float> Pack(ReadOnlySpan<float> input, Span<float> buffer, CancellationToken ct)
    {
        var encoded = buffer[..(input.Length / 32 * JevOsActivations.GroupBytes / sizeof(float))];
        JevOsActivations.Pack(input, MemoryMarshal.AsBytes(encoded), ct);
        return encoded;
    }

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, bool foldGate, CancellationToken ct)
    {
        int width = input.Length / rows * sizeof(float) / JevOsActivations.GroupBytes * 32;
        int rowBytes = JevOsQuant.RowBytes(12, width);
        _foldGate = foldGate;
        if (TryRun(weights, input, output, rows, rowBytes, ct, 512 * 1024)) return;
        int columns = output.Length / rows;
        ProjectColumns(weights, input, output, rows, columns, columns, ct);
    }

    protected override void Drain()
    {
        using var placement = new PerformanceCoreScope();
        base.Drain();
    }

    [SkipLocalsInit]
    protected override unsafe void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
#if NET10_0_OR_GREATER
        var activations = MemoryMarshal.AsBytes(input);
        int groups = activations.Length / rows / JevOsActivations.GroupBytes;
        int width = groups * 32;
        int bytes = JevOsQuant.RowBytes(12, width);
        if (width is not (1536 or 2048 or 4608) || rows is < 1 or > 512 || count % 16 != 0 ||
            activations.Length != rows * groups * JevOsActivations.GroupBytes || weights.Length != count * bytes ||
            stride < count || output.Length < (rows - 1) * stride + count)
            throw new ArgumentException("Invalid INT8 projection shard.");

        byte* workspace = stackalloc byte[2 * groups * PanelBytes + 31];
        Span<byte> panel = new((void*)(((nuint)workspace + 31) & ~(nuint)31), 2 * groups * PanelBytes);
        Span<float> up = stackalloc float[_foldGate ? rows * 16 : 0];
        for (int col = 0; col < count; col += 16)
        {
            Span<float> target = _foldGate ? up : output[col..];
            int pitch = _foldGate ? 16 : stride;
            JevOsQ4Packing.Pack(weights.Slice(col * bytes, 8 * bytes), panel, width, ct);
            JevOsQ4Packing.Pack(weights.Slice((col + 8) * bytes, 8 * bytes), panel[(groups * PanelBytes)..], width, ct);
            Multiply(panel, activations, target, groups, rows, pitch, ct);
            if (_foldGate) JevOsProjection.FoldGate(kernels, output[col..], up, rows, stride, ct);
        }
#else
        RequireSupport(kernels);
#endif
    }

#if NET10_0_OR_GREATER
    // Each dot instruction multiplies four signed activations by four unsigned
    // codes in each lane. Two eight-column panels reuse the same broadcasts.
    // At most 32 * 127 * 15 = 60960 accumulates in any one int32 lane.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Multiply(ReadOnlySpan<byte> panel, ReadOnlySpan<byte> activations,
        Span<float> output, int groups, int rows, int stride, CancellationToken ct)
    {
        int pitch = groups * JevOsActivations.GroupBytes;
        fixed (byte* weights = panel, source = activations)
        fixed (float* destination = output)
        for (int row = 0; row < rows; row += 3)
        {
            ct.ThrowIfCancellationRequested();
            byte* a = source + row * pitch;
            byte* b = row + 1 < rows ? a + pitch : a;
            byte* c = row + 2 < rows ? b + pitch : a;
            Vector256<float> y0 = default, y1 = default, y2 = default;
            Vector256<float> z0 = default, z1 = default, z2 = default;
            byte* w = weights;
            byte* v = w + groups * PanelBytes;
            for (int g = 0; g < groups; g++)
            {
                Vector256<int> s0 = default, s1 = default, s2 = default;
                Vector256<int> t0 = default, t1 = default, t2 = default;
                // Unroll all eight broadcasts so AVX-VNNI uses constant offsets.
                Dot4(w, v, a, b, c, 0, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 4, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 8, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 12, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 16, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 20, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 24, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, v, a, b, c, 28, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                var lowScale = Avx.LoadVector256((float*)(w + 256));
                var lowMinimum = Avx.LoadVector256((float*)(w + 288));
                var highScale = Avx.LoadVector256((float*)(v + 256));
                var highMinimum = Avx.LoadVector256((float*)(v + 288));
                y0 = Accumulate(y0, s0, lowScale, lowMinimum, a);
                z0 = Accumulate(z0, t0, highScale, highMinimum, a);
                y1 = Accumulate(y1, s1, lowScale, lowMinimum, b);
                z1 = Accumulate(z1, t1, highScale, highMinimum, b);
                y2 = Accumulate(y2, s2, lowScale, lowMinimum, c);
                z2 = Accumulate(z2, t2, highScale, highMinimum, c);
                w += PanelBytes;
                v += PanelBytes;
                a += JevOsActivations.GroupBytes;
                b += JevOsActivations.GroupBytes;
                c += JevOsActivations.GroupBytes;
            }
            float* target = destination + row * stride;
            Avx.Store(target, y0);
            Avx.Store(target + 8, z0);
            if (row + 1 < rows)
            {
                Avx.Store(target + stride, y1);
                Avx.Store(target + stride + 8, z1);
            }
            if (row + 2 < rows)
            {
                Avx.Store(target + 2 * stride, y2);
                Avx.Store(target + 2 * stride + 8, z2);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Dot4(byte* w, byte* v, byte* a, byte* b, byte* c, int k,
        ref Vector256<int> s0, ref Vector256<int> s1, ref Vector256<int> s2,
        ref Vector256<int> t0, ref Vector256<int> t1, ref Vector256<int> t2)
    {
        var lo = Avx.LoadVector256(w + k * 8);
        var hi = Avx.LoadVector256(v + k * 8);
        var x = Vector256.Create(*(int*)(a + k)).AsSByte();
        s0 = AvxVnni.MultiplyWideningAndAdd(s0, lo, x);
        t0 = AvxVnni.MultiplyWideningAndAdd(t0, hi, x);
        x = Vector256.Create(*(int*)(b + k)).AsSByte();
        s1 = AvxVnni.MultiplyWideningAndAdd(s1, lo, x);
        t1 = AvxVnni.MultiplyWideningAndAdd(t1, hi, x);
        x = Vector256.Create(*(int*)(c + k)).AsSByte();
        s2 = AvxVnni.MultiplyWideningAndAdd(s2, lo, x);
        t2 = AvxVnni.MultiplyWideningAndAdd(t2, hi, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Accumulate(Vector256<float> output, Vector256<int> dot,
        Vector256<float> scale, Vector256<float> minimum, byte* x)
    {
        // Apply both the scale and the minimum to the same reconstructed inputs.
        // Mixing the original sum with an INT8 dot introduces a bias per group.
        var values = Avx.ConvertToVector256Single(dot) * Vector256.Create(*(float*)(x + 32));
        var corrected = Fma.MultiplyAddNegated(minimum, Vector256.Create(*(float*)(x + 36)), output);
        return Fma.MultiplyAdd(scale, values, corrected);
    }
#endif
}
