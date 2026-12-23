using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class JevOsQ8
{
    // Keep the panel path's FP32 lane order for single-query projections.
    // Fall back to pairs of columns for the narrower tail shape.
    internal static unsafe bool TrySingle(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int columns, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma || !Fma.IsSupported || !Avx2.IsSupported) return false;
        int width = input.Length;
        int stride = checked(width / 32 * 34);
        if (columns <= 0 || (columns & 1) != 0 || width == 0 || width % 32 != 0 ||
            weights.Length != (long)columns * stride || output.Length < columns ||
            input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Q8_0 single-row storage.");
        if ((columns & 3) == 0)
        {
            ProjectFour(weights, input, output[..columns], stride, ct);
            ct.ThrowIfCancellationRequested();
            return true;
        }
        ref float x = ref MemoryMarshal.GetReference(input);
        fixed (byte* w = weights)
        for (int col = 0; col < columns; col += 2)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<float> a = default, b = default;
            for (int k = 0, p = col * stride; k < width; k += 32, p += 34)
            {
                byte* left = w + p;
                byte* right = left + stride;
                var sa = Scale(ref *left);
                var sb = Scale(ref *right);
                for (int i = 0; i < 32; i += 8)
                {
                    var v = Vector256.LoadUnsafe(ref x, (nuint)(k + i));
                    a = Fma.MultiplyAdd(Expand(left + i + 2, sa), v, a);
                    b = Fma.MultiplyAdd(Expand(right + i + 2, sb), v, b);
                }
            }
            output[col] = JevOsQuant.Sum(a);
            output[col + 1] = JevOsQuant.Sum(b);
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    // Four columns share one activation load and advance independently.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void ProjectFour(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int stride, CancellationToken ct)
    {
        ref float x = ref MemoryMarshal.GetReference(input);
        fixed (byte* w = weights)
        for (int col = 0; col < output.Length; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<float> a = default, b = default, c = default, d = default;
            for (int k = 0, p = col * stride; k < input.Length; k += 32, p += 34)
            {
                byte* left = w + p;
                byte* right = left + stride;
                byte* third = right + stride;
                byte* last = third + stride;
                var sa = Scale(ref *left);
                var sb = Scale(ref *right);
                var sc = Scale(ref *third);
                var sd = Scale(ref *last);
                for (int i = 0; i < 32; i += 8)
                {
                    var v = Vector256.LoadUnsafe(ref x, (nuint)(k + i));
                    a = Fma.MultiplyAdd(Expand(left + i + 2, sa), v, a);
                    b = Fma.MultiplyAdd(Expand(right + i + 2, sb), v, b);
                    c = Fma.MultiplyAdd(Expand(third + i + 2, sc), v, c);
                    d = Fma.MultiplyAdd(Expand(last + i + 2, sd), v, d);
                }
            }
            output[col] = JevOsQuant.Sum(a);
            output[col + 1] = JevOsQuant.Sum(b);
            output[col + 2] = JevOsQuant.Sum(c);
            output[col + 3] = JevOsQuant.Sum(d);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Expand(byte* src, Vector256<float> scale) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)src)) * scale;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Scale(ref byte block) =>
        Vector256.Create(JevOsQuant.Scale(MemoryMarshal.CreateReadOnlySpan(ref block, sizeof(ushort))));

    // Four signed eight-byte reads cover one Q8_0 block after its Half scale.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Decode(CpuKernelDispatch cpu, ReadOnlySpan<byte> src, Span<float> tile, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported)
        {
            CpuWeightTiles.DecodeQ8(cpu, src, tile, ct);
            return;
        }
        if (tile.Length % 32 != 0 || tile.Length / 32 * 34L != src.Length || src.Overlaps(MemoryMarshal.AsBytes(tile)))
            throw new ArgumentException("Invalid Q8_0 panel.");
        fixed (byte* start = src)
        {
            // A group reads four 34-byte blocks and writes 128 floats.
            // The validated remainder always consists of full blocks.
            int p = 0, offset = 0;
            ref float target = ref MemoryMarshal.GetReference(tile);
            for (; p <= tile.Length - 128; p += 128, offset += 136)
            {
                if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
                byte* block = start + offset;
                DecodeBlock(block, ref Unsafe.Add(ref target, p));
                DecodeBlock(block + 34, ref Unsafe.Add(ref target, p + 32));
                DecodeBlock(block + 68, ref Unsafe.Add(ref target, p + 64));
                DecodeBlock(block + 102, ref Unsafe.Add(ref target, p + 96));
            }
            for (; p < tile.Length; p += 32, offset += 34)
            {
                if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
                DecodeBlock(start + offset, ref Unsafe.Add(ref target, p));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void DecodeBlock(byte* block, ref float dst)
    {
        var scale = Scale(ref *block);
        Expand(block + 2, scale).StoreUnsafe(ref dst);
        Expand(block + 10, scale).StoreUnsafe(ref dst, 8);
        Expand(block + 18, scale).StoreUnsafe(ref dst, 16);
        Expand(block + 26, scale).StoreUnsafe(ref dst, 24);
    }
}
