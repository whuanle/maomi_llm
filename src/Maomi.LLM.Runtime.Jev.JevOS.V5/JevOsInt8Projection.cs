using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class JevOsInt8Projection
{
    internal static bool Supported(CpuKernelDispatch cpu)
    {
#if NET10_0_OR_GREATER
        return cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported && AvxVnni.IsSupported;
#else
        return false;
#endif
    }

    [SkipLocalsInit]
    internal static void Run(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, bool foldGate, bool packed, CancellationToken ct)
    {
#if NET10_0_OR_GREATER
        var activations = MemoryMarshal.AsBytes(input);
        if (rows is < 1 or > JevOsRuntime.MaximumPromptTokens || count <= 0 || count % 16 != 0 ||
            stride < count || output.Length < (rows - 1) * stride + count)
            throw new ArgumentException("Invalid INT8 projection shape.");
        int groups = activations.Length / rows / JevOsActivations.GroupBytes;
        int panelBytes = groups * JevOsPackedWeights.GroupBytes;
        int sourceBytes = packed ? panelBytes : groups * 16 * 34;
        if (groups is not (48 or 64 or 144) || activations.Length != rows * groups * JevOsActivations.GroupBytes ||
            weights.Length != count / 16 * sourceBytes)
            throw new ArgumentException("Invalid INT8 projection buffers.");

        Span<byte> scratch = stackalloc byte[packed ? 0 : panelBytes];
        Span<float> up = stackalloc float[foldGate ? rows * 16 : 0];
        for (int col = 0; col < count; col += 16)
        {
            var target = foldGate ? up : output[col..];
            var block = weights.Slice(col / 16 * sourceBytes, sourceBytes);
            if (!packed) JevOsPackedWeights.Pack(block, scratch, groups * 32, ct);
            Multiply(packed ? block : scratch, activations, target, groups, rows, foldGate ? 16 : stride, ct);
            if (foldGate) JevOsProjection.FoldGate(cpu, output[col..], up, rows, stride, ct);
        }
#else
        throw new PlatformNotSupportedException();
#endif
    }

#if NET10_0_OR_GREATER
    // Each lane starts at -128 * sum(a). Adding (w + 128) * a recovers
    // the signed Q8_0 dot exactly before floating-point rescaling.
    // The correction plus all 32 unsigned products fits easily into int32.
    // Inline the eight steps so the JIT can use constant broadcast offsets.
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
            for (int g = 0; g < groups; g++)
            {
                var s0 = Vector256.Create(*(int*)(a + 36));
                var s1 = Vector256.Create(*(int*)(b + 36));
                var s2 = Vector256.Create(*(int*)(c + 36));
                var t0 = s0;
                var t1 = s1;
                var t2 = s2;
                Dot4(w, a, b, c, 0, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 4, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 8, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 12, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 16, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 20, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 24, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                Dot4(w, a, b, c, 28, ref s0, ref s1, ref s2, ref t0, ref t1, ref t2);
                var lowScale = Avx.LoadVector256((float*)(w + 512));
                var highScale = Avx.LoadVector256((float*)(w + 544));
                Accumulate(ref y0, ref z0, s0, t0, lowScale, highScale, a);
                Accumulate(ref y1, ref z1, s1, t1, lowScale, highScale, b);
                Accumulate(ref y2, ref z2, s2, t2, lowScale, highScale, c);
                w += JevOsPackedWeights.GroupBytes;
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
    private static unsafe void Dot4(byte* w, byte* a, byte* b, byte* c, int k,
        ref Vector256<int> s0, ref Vector256<int> s1, ref Vector256<int> s2,
        ref Vector256<int> t0, ref Vector256<int> t1, ref Vector256<int> t2)
    {
        var lo = Avx.LoadVector256(w + k * 8);
        var hi = Avx.LoadVector256(w + 256 + k * 8);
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
    private static unsafe void Accumulate(ref Vector256<float> y, ref Vector256<float> z,
        Vector256<int> lo, Vector256<int> hi, Vector256<float> lowScale, Vector256<float> highScale, byte* input)
    {
        var scale = Vector256.Create(*(float*)(input + 32));
        y = Fma.MultiplyAdd(Avx.ConvertToVector256Single(lo) * scale, lowScale, y);
        z = Fma.MultiplyAdd(Avx.ConvertToVector256Single(hi) * scale, highScale, z);
    }
#endif
}
