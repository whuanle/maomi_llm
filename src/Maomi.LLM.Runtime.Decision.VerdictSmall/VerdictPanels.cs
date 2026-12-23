using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// One 81 MiB set of immutable FP32 projection weights per loaded Verdict
// model, within its 512 MiB constants allowance. No user input is retained.
internal sealed class VerdictPanels
{
    private static readonly ConditionalWeakTable<DecisionModelConstants, VerdictPanels> Loaded = new();
    private readonly byte[]?[] _slots = new byte[VerdictSmallDefinition.Specs.Length][];

    internal static VerdictPanels For(DecisionModelConstants constants) =>
        Loaded.GetValue(constants, static _ => new VerdictPanels());

    internal ReadOnlySpan<byte> Get(int slot, ReadOnlySpan<byte> source, int width, CancellationToken ct)
    {
        byte[]? existing = Volatile.Read(ref _slots[slot]);
        if (existing is not null) return existing;
        lock (_slots)
        {
            if (_slots[slot] is { } ready) return ready;
            var bytes = GC.AllocateUninitializedArray<byte>(source.Length);
            var dest = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            var matrix = MemoryMarshal.Cast<byte, float>(source);
            Pack(matrix, dest, width, width, matrix.Length / width, ct);
            Volatile.Write(ref _slots[slot], bytes);
            return bytes;
        }
    }

    // Dense matrices have whole panels. At the end of a sequence overlap
    // the previous panel rather than passing padding into the softmax.
    internal static void Pack(ReadOnlySpan<float> source, Span<float> dest, int width, int stride,
        int columns, CancellationToken ct)
    {
        for (int col = 0; col < columns; col += 16)
        {
            ct.ThrowIfCancellationRequested();
            int start = Math.Min(col, columns - 16);
            for (int i = 0; i < width; i += 8)
            {
                var target = dest[(col * width + i * 16)..];
                Transpose(source[(start * stride + i)..], stride, target);
                Transpose(source[((start + 8) * stride + i)..], stride, target[8..]);
            }
        }
    }

    // Transpose eight channels from eight rows. Two halves fill a panel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose(ReadOnlySpan<float> src, int stride, Span<float> dest)
    {
        var x0 = Vector256.Create(src[0..]);
        var x1 = Vector256.Create(src[(1 * stride)..]);
        var x2 = Vector256.Create(src[(2 * stride)..]);
        var x3 = Vector256.Create(src[(3 * stride)..]);
        var x4 = Vector256.Create(src[(4 * stride)..]);
        var x5 = Vector256.Create(src[(5 * stride)..]);
        var x6 = Vector256.Create(src[(6 * stride)..]);
        var x7 = Vector256.Create(src[(7 * stride)..]);
        var lo0 = Avx.UnpackLow(x0, x1);
        var hi0 = Avx.UnpackHigh(x0, x1);
        var lo2 = Avx.UnpackLow(x2, x3);
        var hi2 = Avx.UnpackHigh(x2, x3);
        var lo4 = Avx.UnpackLow(x4, x5);
        var hi4 = Avx.UnpackHigh(x4, x5);
        var lo6 = Avx.UnpackLow(x6, x7);
        var hi6 = Avx.UnpackHigh(x6, x7);
        var a0 = Avx.Shuffle(lo0, lo2, 0x44);
        var b0 = Avx.Shuffle(lo4, lo6, 0x44);
        Avx.Permute2x128(a0, b0, 0x20).CopyTo(dest[0..]);
        Avx.Permute2x128(a0, b0, 0x31).CopyTo(dest[64..]);
        var a1 = Avx.Shuffle(lo0, lo2, 0xee);
        var b1 = Avx.Shuffle(lo4, lo6, 0xee);
        Avx.Permute2x128(a1, b1, 0x20).CopyTo(dest[16..]);
        Avx.Permute2x128(a1, b1, 0x31).CopyTo(dest[80..]);
        var a2 = Avx.Shuffle(hi0, hi2, 0x44);
        var b2 = Avx.Shuffle(hi4, hi6, 0x44);
        Avx.Permute2x128(a2, b2, 0x20).CopyTo(dest[32..]);
        Avx.Permute2x128(a2, b2, 0x31).CopyTo(dest[96..]);
        var a3 = Avx.Shuffle(hi0, hi2, 0xee);
        var b3 = Avx.Shuffle(hi4, hi6, 0xee);
        Avx.Permute2x128(a3, b3, 0x20).CopyTo(dest[48..]);
        Avx.Permute2x128(a3, b3, 0x31).CopyTo(dest[112..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Multiply(ReadOnlySpan<float> matrix, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int stride, CancellationToken ct)
    {
        // Column partitions retain the full output stride. For attention
        // the last panel may extend up to 15 columns beyond that stride.
        if (width is not (32 or 384 or 1536))
            throw new ArgumentOutOfRangeException(nameof(width));
        int columns = matrix.Length / width;
        if (rows is < 6 or > 512 || stride is < 16 or > 1536 || columns > 1536 ||
            columns < 16 || columns % 16 != 0 || matrix.Length != columns * width ||
            input.Length < rows * width || output.Length < (rows - 1) * stride + Math.Min(columns, stride))
            throw new ArgumentException("Invalid Verdict panel dimensions.");
        for (int col = 0; col < columns; col += 16)
        {
            ct.ThrowIfCancellationRequested();
            for (int start = 0; start < rows; start += 6)
            {
                int row = Math.Min(start, rows - 6);
                Tile(in matrix[col * width], in input[row * width], ref output[row * stride + Math.Min(col, stride - 16)], width, stride);
            }
        }
    }

    // Six token rows share a panel of sixteen output channels. The last
    // partial tile overlaps only rows owned by this worker.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Tile(ref readonly float weights, ref readonly float input, ref float output,
        int width, int stride)
    {
        ref float w = ref Unsafe.AsRef(in weights);
        ref float x0 = ref Unsafe.AsRef(in input);
        ref float x1 = ref Unsafe.Add(ref x0, width);
        ref float x2 = ref Unsafe.Add(ref x1, width);
        ref float x3 = ref Unsafe.Add(ref x2, width);
        ref float x4 = ref Unsafe.Add(ref x3, width);
        ref float x5 = ref Unsafe.Add(ref x4, width);
        Vector256<float> a0 = default, b0 = default;
        Vector256<float> a1 = default, b1 = default;
        Vector256<float> a2 = default, b2 = default;
        Vector256<float> a3 = default, b3 = default;
        Vector256<float> a4 = default, b4 = default;
        Vector256<float> a5 = default, b5 = default;
        for (nuint k = 0; k < (nuint)width; k++)
        {
            var low = Vector256.LoadUnsafe(ref w, k * 16);
            var high = Vector256.LoadUnsafe(ref w, k * 16 + 8);
            var x = Vector256.Create(Unsafe.Add(ref x0, k));
            a0 = Fma.MultiplyAdd(low, x, a0);
            b0 = Fma.MultiplyAdd(high, x, b0);
            x = Vector256.Create(Unsafe.Add(ref x1, k));
            a1 = Fma.MultiplyAdd(low, x, a1);
            b1 = Fma.MultiplyAdd(high, x, b1);
            x = Vector256.Create(Unsafe.Add(ref x2, k));
            a2 = Fma.MultiplyAdd(low, x, a2);
            b2 = Fma.MultiplyAdd(high, x, b2);
            x = Vector256.Create(Unsafe.Add(ref x3, k));
            a3 = Fma.MultiplyAdd(low, x, a3);
            b3 = Fma.MultiplyAdd(high, x, b3);
            x = Vector256.Create(Unsafe.Add(ref x4, k));
            a4 = Fma.MultiplyAdd(low, x, a4);
            b4 = Fma.MultiplyAdd(high, x, b4);
            x = Vector256.Create(Unsafe.Add(ref x5, k));
            a5 = Fma.MultiplyAdd(low, x, a5);
            b5 = Fma.MultiplyAdd(high, x, b5);
        }
        a0.StoreUnsafe(ref output, 0 * (nuint)stride);
        b0.StoreUnsafe(ref output, 0 * (nuint)stride + 8);
        a1.StoreUnsafe(ref output, 1 * (nuint)stride);
        b1.StoreUnsafe(ref output, 1 * (nuint)stride + 8);
        a2.StoreUnsafe(ref output, 2 * (nuint)stride);
        b2.StoreUnsafe(ref output, 2 * (nuint)stride + 8);
        a3.StoreUnsafe(ref output, 3 * (nuint)stride);
        b3.StoreUnsafe(ref output, 3 * (nuint)stride + 8);
        a4.StoreUnsafe(ref output, 4 * (nuint)stride);
        b4.StoreUnsafe(ref output, 4 * (nuint)stride + 8);
        a5.StoreUnsafe(ref output, 5 * (nuint)stride);
        b5.StoreUnsafe(ref output, 5 * (nuint)stride + 8);
    }
}
