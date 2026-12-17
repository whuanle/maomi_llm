using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

internal static class JevOsQ8
{
    // The final layer of a single prompt has one query. Stream two independent
    // output columns, keeping the FP32 lane order of the four-column panel path.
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Expand(byte* src, Vector256<float> scale) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)src)) * scale;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Scale(ref byte block) =>
        Vector256.Create(JevOsQuant.Scale(MemoryMarshal.CreateReadOnlySpan(ref block, sizeof(ushort))));

    // Four signed eight-byte reads cover one Q8_0 block after its Half scale.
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
        for (int p = 0, offset = 0; p < tile.Length; p += 32, offset += 34)
        {
            if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
            byte* block = start + offset;
            var scale = Scale(ref *block);
            var dst = tile.Slice(p, 32);
            Expand(block + 2, scale).CopyTo(dst);
            Expand(block + 10, scale).CopyTo(dst[8..]);
            Expand(block + 18, scale).CopyTo(dst[16..]);
            Expand(block + 26, scale).CopyTo(dst[24..]);
        }
    }
}
