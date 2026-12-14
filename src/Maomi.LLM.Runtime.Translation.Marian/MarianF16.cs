using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianF16
{
    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || rows < 1 || input.Length % rows != 0)
            return false;
        int width = input.Length / rows, columns = output.Length / rows;
        if (width is not (512 or 2048) || columns < 4) return false;
        if (output.Length % rows != 0 || (long)columns * width * 2 != weights.Length ||
            input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Marian F16 projection storage.");

        ct.ThrowIfCancellationRequested();
        var bits = MemoryMarshal.Cast<byte, ushort>(weights);
        if (rows == 1)
            Decode(cpu.UsesFma, bits, input, output, ct);
        else
            Encode(cpu, bits, input, output, rows, width, columns, ct);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    // Expand a four-column panel once for the whole source. The mapped F32
    // kernel retains its original lane order and writes into the full stride.
    private static void Encode(CpuKernelDispatch cpu, ReadOnlySpan<ushort> bits,
        ReadOnlySpan<float> input, Span<float> output, int rows, int width, int columns, CancellationToken ct)
    {
        Span<float> panel = stackalloc float[4 * width];
        for (int col = 0; col < columns; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            col = Math.Min(col, columns - 4);
            var weights = bits.Slice(col * width, panel.Length);
            ExpandPanel(weights, panel);
            if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, output[col..], rows, columns, ct))
                throw new InvalidOperationException("Invalid Marian F32 panel.");
        }
    }

    internal static void ExpandPanel(ReadOnlySpan<ushort> weights, Span<float> panel)
    {
        if (weights.Length != panel.Length || weights.Length % 8 != 0)
            throw new ArgumentException("Invalid F16 panel size.");
        var max = Vector256<int>.Zero;
        for (int k = 0; k < panel.Length; k += 8)
        {
            var bits = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(weights), (nuint)k);
            Expand(bits, ref max).StoreUnsafe(ref MemoryMarshal.GetReference(panel), (nuint)k);
        }
        Validate(max);
    }

    private static void Decode(bool fma, ReadOnlySpan<ushort> bits, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken ct)
    {
        int col = 0;
        // Share the activation load across two independent columns without
        // changing the eight accumulation lanes or horizontal reduction order.
        for (; col + 1 < output.Length; col += 2)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var pair = bits.Slice(col * input.Length, 2 * input.Length);
            ref ushort first = ref MemoryMarshal.GetReference(pair);
            ref ushort second = ref MemoryMarshal.GetReference(pair[input.Length..]);
            Vector256<int> maxA = default, maxB = default;
            Vector256<float> a = default, b = default;
            for (int k = 0; k < input.Length; k += 8)
            {
                var wa = Expand(Vector128.LoadUnsafe(ref first, (nuint)k), ref maxA);
                var wb = Expand(Vector128.LoadUnsafe(ref second, (nuint)k), ref maxB);
                var x = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(input), (nuint)k);
                a = fma ? Fma.MultiplyAdd(wa, x, a) : a + wa * x;
                b = fma ? Fma.MultiplyAdd(wb, x, b) : b + wb * x;
            }
            Validate(Avx2.Max(maxA, maxB));
            output[col] = Sum(a);
            output[col + 1] = Sum(b);
        }
        if (col < output.Length)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var weights = bits.Slice(col * input.Length, input.Length);
            var max = Vector256<int>.Zero;
            var sum = Vector256<float>.Zero;
            for (int k = 0; k < input.Length; k += 8)
            {
                var w = Expand(Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(weights), (nuint)k), ref max);
                var x = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(input), (nuint)k);
                sum = fma ? Fma.MultiplyAdd(w, x, sum) : sum + w * x;
            }
            Validate(max);
            output[col] = Sum(sum);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Sum(Vector256<float> sum) =>
        0f + sum.GetElement(0) + sum.GetElement(1) + sum.GetElement(2) + sum.GetElement(3)
        + sum.GetElement(4) + sum.GetElement(5) + sum.GetElement(6) + sum.GetElement(7);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<ushort> bits, ref Vector256<int> max)
    {
        var raw = Avx2.ConvertToVector256Int32(bits);
        var sign = Avx2.ShiftLeftLogical(raw, 16) & Vector256.Create(int.MinValue);
        var magnitude = raw & Vector256.Create(0x7fff);
        max = Avx2.Max(max, magnitude);
        var rebased = Avx2.ShiftLeftLogical(magnitude, 13) + Vector256.Create(0x38000000);
        // Zero/subnormals borrow the implicit 1 of 2^-14 and subtract it
        // exactly in FP32. No intermediate denormals, even with FTZ enabled.
        var correction = Avx2.CompareGreaterThan(Vector256.Create(1024), magnitude) & Vector256.Create(0x38800000);
        var value = (rebased | correction).AsSingle() - correction.AsSingle();
        return (value.AsInt32() | sign).AsSingle();
    }
    // A single check for each panel or decoder pair covers all its weights.
    private static void Validate(Vector256<int> max)
    {
        if (Avx.MoveMask(Avx2.CompareGreaterThan(max, Vector256.Create(0x7bff)).AsSingle()) != 0)
            throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite Marian F16 weight.", "tensor");
    }
}
