using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.CompilerServices;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// Source-linked by the four implementations. Keep the contract package free of kernels.
internal static class EmbeddingProjection
{
    // Opt in only for encoder profiles with contiguous, unpadded rows.
    internal static void Project(CpuKernelDispatch cpu, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, int width, int stride,
        int column, int columns, CancellationToken ct, bool encoder = false)
    {
        if (width <= 0 || rows < 1 || columns <= 0 || column < 0 || stride < columns || column > stride - columns ||
            weights.Length != checked(columns * width) || input.Length != checked(rows * width) ||
            output.Length < checked((rows - 1) * stride + column + columns) || input.Overlaps(output) || weights.Overlaps(output))
            throw new ArgumentException("Invalid embedding projection.");
        ct.ThrowIfCancellationRequested();
        if (encoder && cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported &&
            rows >= 3 && columns % 4 == 0 && width is 384 or 512 or 1536 or 2048)
        {
            int fullRows = rows / 3 * 3;
            for (int c = 0; c < columns; c += 4)
            {
                ref float w = ref Unsafe.AsRef(in weights[c * width]);
                for (int row = 0; row < fullRows; row += 3)
                {
                    ct.ThrowIfCancellationRequested();
                    Tile(ref w, ref Unsafe.AsRef(in input[row * width]), ref output[row * stride + column + c], width, stride);
                }
            }
            ct.ThrowIfCancellationRequested();
            if (fullRows == rows) return;
            input = input[(fullRows * width)..];
            output = output[(fullRows * stride)..];
            rows -= fullRows;
        }
        if (MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(weights), input, output[column..], rows, stride, ct))
            return;

        for (int c = 0; c < columns; c++)
        {
            var w = weights.Slice(c * width, width);
            for (int r = 0; r < rows; r++)
            {
                if ((r & 15) == 0) ct.ThrowIfCancellationRequested();
                output[r * stride + column + c] = cpu.Dot(w, input.Slice(r * width, width));
            }
        }
    }

    // Three tokens by four outputs. All 12 accumulators stay in FP32 and
    // reduce in the original lane order. The caller checks extents and tails.
    private static void Tile(ref float weights, ref float input, ref float output, int width, int stride)
    {
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (int k = 0; k < width; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref input, (nuint)k);
            var b = Vector256.LoadUnsafe(ref input, (nuint)(k + width));
            var c = Vector256.LoadUnsafe(ref input, (nuint)(k + 2 * width));
            var w = Vector256.LoadUnsafe(ref weights, (nuint)k);
            a0 = Fma.MultiplyAdd(w, a, a0);
            b0 = Fma.MultiplyAdd(w, b, b0);
            c0 = Fma.MultiplyAdd(w, c, c0);
            w = Vector256.LoadUnsafe(ref weights, (nuint)(k + width));
            a1 = Fma.MultiplyAdd(w, a, a1);
            b1 = Fma.MultiplyAdd(w, b, b1);
            c1 = Fma.MultiplyAdd(w, c, c1);
            w = Vector256.LoadUnsafe(ref weights, (nuint)(k + 2 * width));
            a2 = Fma.MultiplyAdd(w, a, a2);
            b2 = Fma.MultiplyAdd(w, b, b2);
            c2 = Fma.MultiplyAdd(w, c, c2);
            w = Vector256.LoadUnsafe(ref weights, (nuint)(k + 3 * width));
            a3 = Fma.MultiplyAdd(w, a, a3);
            b3 = Fma.MultiplyAdd(w, b, b3);
            c3 = Fma.MultiplyAdd(w, c, c3);
        }
        Reduce(a0, a1, a2, a3).StoreUnsafe(ref output);
        Reduce(b0, b1, b2, b3).StoreUnsafe(ref output, (nuint)stride);
        Reduce(c0, c1, c2, c3).StoreUnsafe(ref output, (nuint)(stride * 2));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Reduce(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        // Transpose both halves together so each addition advances four dots.
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x = Avx.Shuffle(ab0, cd0, 0x44);
        var y = Avx.Shuffle(ab0, cd0, 0xee);
        var z = Avx.Shuffle(ab1, cd1, 0x44);
        var t = Avx.Shuffle(ab1, cd1, 0xee);
        return Vector128<float>.Zero + x.GetLower() + y.GetLower() + z.GetLower() + t.GetLower()
            + x.GetUpper() + y.GetUpper() + z.GetUpper() + t.GetUpper();
    }
}
