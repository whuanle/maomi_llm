using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Translation;

internal static class TranslationQ8
{
    // A two- or three-row decode shares each expanded block in registers.
    // Accumulators preserve the eight F32 lanes of the single-row kernel.
    internal static void ProjectBatch(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int columns, CancellationToken ct)
    {
        if (rows is not (2 or 3) || input.Length != rows * 6144 ||
            columns < 2 || (columns & 1) != 0 || columns > stride || output.Length < (rows - 1L) * stride + columns ||
            weights.Length != (long)columns * (input.Length / rows / 32 * 34) ||
            input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Q8_0 batch storage.");
        if (rows == 2) Multiply<Two>(weights, input, output, stride, columns, ct);
        else Multiply<Three>(weights, input, output, stride, columns, ct);
    }

    private readonly struct Two;
    private readonly struct Three;

    private static unsafe void Multiply<T>(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int stride, int columns, CancellationToken ct) where T : struct
    {
        bool three = typeof(T) == typeof(Three);
        int width = input.Length / (three ? 3 : 2);
        int bytes = width / 32 * 34;
        ref float x = ref MemoryMarshal.GetReference(input);
        ref float y = ref Unsafe.Add(ref x, width);
        ref float z = ref Unsafe.Add(ref y, three ? width : 0);
        fixed (byte* start = weights)
        for (int col = 0; col < columns; col += 2)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<float> a = default, b = default, c = default, d = default, e = default, f = default;
            for (int k = 0, p = col * bytes; k < width; k += 32, p += 34)
            {
                byte* left = start + p;
                byte* right = left + bytes;
                var sa = Scale(ref *left);
                var sb = Scale(ref *right);
                for (int i = 0; i < 32; i += 8)
                {
                    var l = Expand(left + 2 + i, sa);
                    var r = Expand(right + 2 + i, sb);
                    var first = Vector256.LoadUnsafe(ref x, (nuint)(k + i));
                    var second = Vector256.LoadUnsafe(ref y, (nuint)(k + i));
                    a = Fma.MultiplyAdd(l, first, a);
                    b = Fma.MultiplyAdd(r, first, b);
                    c = Fma.MultiplyAdd(l, second, c);
                    d = Fma.MultiplyAdd(r, second, d);
                    if (three)
                    {
                        var third = Vector256.LoadUnsafe(ref z, (nuint)(k + i));
                        e = Fma.MultiplyAdd(l, third, e);
                        f = Fma.MultiplyAdd(r, third, f);
                    }
                }
            }
            output[col] = TranslationQuant.Sum(a);
            output[col + 1] = TranslationQuant.Sum(b);
            output[col + stride] = TranslationQuant.Sum(c);
            output[col + stride + 1] = TranslationQuant.Sum(d);
            if (three)
            {
                output[col + 2 * stride] = TranslationQuant.Sum(e);
                output[col + 2 * stride + 1] = TranslationQuant.Sum(f);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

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
            output[col] = TranslationQuant.Sum(a);
            output[col + 1] = TranslationQuant.Sum(b);
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Expand(byte* src, Vector256<float> scale) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)src)) * scale;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Scale(ref byte block) =>
        Vector256.Create(TranslationQuant.Scale(MemoryMarshal.CreateReadOnlySpan(ref block, sizeof(ushort))));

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
