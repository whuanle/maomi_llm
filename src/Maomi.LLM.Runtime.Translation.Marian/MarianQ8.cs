using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianQ8
{
    // A source token sequence reuses every Q8_0 block. Expand once into
    // a 4-column panel (8 or 32 KiB), then project all source rows.
    internal static bool TryEncode(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || rows < 2 ||
            input.Length % rows != 0 || output.Length % rows != 0) return false;
        int width = input.Length / rows, columns = output.Length / rows;
        if (width is not (512 or 2048) || columns is not (512 or 2048)) return false;
        int panelBytes = 4 * width / 32 * 34;
        if (weights.Length != columns / 4 * panelBytes || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid encoder Q8_0 projection storage.");
        Span<float> panel = stackalloc float[4 * width];
        for (int col = 0; col < columns; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            var source = weights.Slice(col / 4 * panelBytes, panelBytes);
            ref float target = ref MemoryMarshal.GetReference(panel);
            for (int i = 0, p = 0; i < panel.Length; i += 32, p += 34)
            {
                var block = source.Slice(p, 34);
                var scale = Scale(block);
                Expand(block, 2, scale).StoreUnsafe(ref target, (nuint)i);
                Expand(block, 10, scale).StoreUnsafe(ref target, (nuint)(i + 8));
                Expand(block, 18, scale).StoreUnsafe(ref target, (nuint)(i + 16));
                Expand(block, 26, scale).StoreUnsafe(ref target, (nuint)(i + 24));
            }
            if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, output[col..], rows, columns, ct))
                throw new InvalidOperationException("Invalid Marian Q8_0 panel.");
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Scale(ReadOnlySpan<byte> block)
    {
        int bits = BinaryPrimitives.ReadUInt16LittleEndian(block);
        int magnitude = bits & 0x7fff;
        float multiplier = magnitude is >= 0x400 and < 0x7c00
            ? BitConverter.Int32BitsToSingle(((bits & 0x8000) << 16) | ((magnitude << 13) + 0x38000000))
            : (float)BitConverter.UInt16BitsToHalf((ushort)bits);
        return Vector256.Create(multiplier);
    }

    // Callers always pass a complete block, with bytes 2..33 containing signed codes.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(ReadOnlySpan<byte> block, nuint offset, Vector256<float> scale)
    {
        var codes = Vector64.LoadUnsafe(ref MemoryMarshal.GetReference(block), offset).AsSByte().ToVector128Unsafe();
        return scale * Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(codes));
    }

    // Decode each 34-byte block's scale once per decoder token, retaining the
    // same eight accumulation lanes as the multi-row mapped projection.
    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || input.Length is not (512 or 2048))
            return false;
        int rowBytes = input.Length / 32 * 34;
        if ((long)rowBytes * output.Length != weights.Length || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid decoder projection storage.");

        bool fma = cpu.UsesFma;
        int col = 0;
        // Two output columns share the four activation loads. Independent
        // accumulators preserve the original lane and Q8_0 block order.
        for (; col + 1 < output.Length; col += 2)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var left = weights.Slice(col * rowBytes, rowBytes);
            var right = weights.Slice((col + 1) * rowBytes, rowBytes);
            Vector256<float> a = default, b = default;
            ref float x = ref MemoryMarshal.GetReference(input);
            for (int p = 0, offset = 0; p < input.Length; p += 32, offset += 34)
            {
                var l = left.Slice(offset, 34);
                var r = right.Slice(offset, 34);
                var ls = Scale(l);
                var rs = Scale(r);
                Update(ref a, ref b, Vector256.LoadUnsafe(ref x, (nuint)p), l, r, 2, ls, rs, fma);
                Update(ref a, ref b, Vector256.LoadUnsafe(ref x, (nuint)(p + 8)), l, r, 10, ls, rs, fma);
                Update(ref a, ref b, Vector256.LoadUnsafe(ref x, (nuint)(p + 16)), l, r, 18, ls, rs, fma);
                Update(ref a, ref b, Vector256.LoadUnsafe(ref x, (nuint)(p + 24)), l, r, 26, ls, rs, fma);
            }
            output[col] = Sum(a);
            output[col + 1] = Sum(b);
        }
        for (; col < output.Length; col++)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var row = weights.Slice(col * rowBytes, rowBytes);
            var sum = Vector256<float>.Zero;
            for (int p = 0, offset = 0; p < input.Length; p += 32, offset += 34)
            {
                var block = row.Slice(offset, 34);
                var scale = Scale(block);
                ref float x = ref MemoryMarshal.GetReference(input);
                var x0 = Vector256.LoadUnsafe(ref x, (nuint)p);
                var x1 = Vector256.LoadUnsafe(ref x, (nuint)(p + 8));
                var x2 = Vector256.LoadUnsafe(ref x, (nuint)(p + 16));
                var x3 = Vector256.LoadUnsafe(ref x, (nuint)(p + 24));
                var w0 = Expand(block, 2, scale);
                var w1 = Expand(block, 10, scale);
                var w2 = Expand(block, 18, scale);
                var w3 = Expand(block, 26, scale);
                sum = fma ? Fma.MultiplyAdd(w0, x0, sum) : sum + w0 * x0;
                sum = fma ? Fma.MultiplyAdd(w1, x1, sum) : sum + w1 * x1;
                sum = fma ? Fma.MultiplyAdd(w2, x2, sum) : sum + w2 * x2;
                sum = fma ? Fma.MultiplyAdd(w3, x3, sum) : sum + w3 * x3;
            }
            output[col] = Sum(sum);
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Update(ref Vector256<float> a, ref Vector256<float> b, Vector256<float> x,
        ReadOnlySpan<byte> l, ReadOnlySpan<byte> r, nuint offset, Vector256<float> ls, Vector256<float> rs, bool fma)
    {
        var w0 = Expand(l, offset, ls);
        var w1 = Expand(r, offset, rs);
        a = fma ? Fma.MultiplyAdd(w0, x, a) : a + w0 * x;
        b = fma ? Fma.MultiplyAdd(w1, x, b) : b + w1 * x;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Sum(Vector256<float> sum) =>
        0f + sum.GetElement(0) + sum.GetElement(1) + sum.GetElement(2) + sum.GetElement(3)
                + sum.GetElement(4) + sum.GetElement(5) + sum.GetElement(6) + sum.GetElement(7);
}
