using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Kernels;

/// <summary>Decode consecutive weight blocks into a bounded, caller-owned tile.</summary>
public static class CpuWeightTiles
{
    public static void DecodeQ8(CpuKernelDispatch cpu, ReadOnlySpan<byte> source, Span<float> tile, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        if (tile.Length % 32 != 0 || source.Length != checked(tile.Length / 32 * 34) ||
            source.Overlaps(MemoryMarshal.AsBytes(tile)))
            throw new ArgumentException("Expected disjoint Q8_0 blocks and complete output rows.");
        bool avx = cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
        for (int i = 0; i < tile.Length; i += 32)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var block = tile.Slice(i, 32);
            if (avx) Avx2WeightDecoder.Decode(source, WeightEncoding.Q8_0, i, block);
            else QuantizedKernels.Decode(source, WeightEncoding.Q8_0, i, block);
        }
        ct.ThrowIfCancellationRequested();
    }

    public static void DecodeBFloat16(CpuKernelDispatch cpu, ReadOnlySpan<byte> source, Span<float> tile, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        if (source.Length != checked(tile.Length * 2) || source.Overlaps(MemoryMarshal.AsBytes(tile)))
            throw new ArgumentException("Expected disjoint BF16 weights and matching output.");
        int i = 0;
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; i <= tile.Length - 8; i += 8)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var raw = Vector128.Create(source.Slice(2 * i, 16)).AsUInt16();
                Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(raw), 16).AsSingle().CopyTo(tile[i..]);
            }
        }
        BFloat16Kernels.Decode(source[(2 * i)..], tile[i..], ct);
    }
}
