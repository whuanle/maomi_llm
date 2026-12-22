using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels;

/// <summary>
/// Read-only 8-column panels. Construct once under a model's constant reservation.
/// Default accumulation matches the double-precision scalar reference. FP32 panels require explicit opt-in.
/// </summary>
public sealed class PackedLinear
{
    public const int TileRows = 4;
    public const int FastTileRows = 8;
    private const int Width = 8, Rows = TileRows;
    private readonly float[] _panels;
    public int Inner { get; }
    public int Columns { get; }
    public int ScratchElements => checked(Rows * Columns);
    public int PreferredScratchElements(CpuKernelDispatch cpu)
        => cpu.UsesFp32Fma && Columns <= int.MaxValue / FastTileRows
            ? FastTileRows * Columns : ScratchElements;
    private PackedLinear(float[] panels, int inner, int columns)
        => (_panels, Inner, Columns) = (panels, inner, columns);

    public static PackedLinear Pack(ReadOnlySpan<float> weights, int inner, int columns, CancellationToken ct = default)
    {
        if (inner <= 0 || columns <= 0 || columns > int.MaxValue / Rows ||
            weights.Length != TensorOps.ElementCount(inner, columns)) throw new ArgumentException("Invalid weight dimensions.");
        ct.ThrowIfCancellationRequested();
        var panels = new float[weights.Length];
        for (int j = 0; j < columns;)
        {
            int width = Math.Min(Width, columns - j);
            for (int k = 0; k < inner; k++)
            {
                if ((k & 255) == 0) ct.ThrowIfCancellationRequested();
                weights.Slice(k * columns + j, width).CopyTo(panels.AsSpan(j * inner + k * width));
            }
            j += width;
        }
        return new(panels, inner, columns);
    }

    /// <summary>Project contiguous rows through the packed weights, adding one bias per column.</summary>
    public void Project(CpuKernelDispatch cpu, ReadOnlySpan<float> input, ReadOnlySpan<float> bias,
        Span<float> output, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        int rows = input.Length / Inner;
        if (input.Length % Inner != 0 || bias.Length != Columns || (long)rows * Columns != output.Length)
            throw new ArgumentException("Projection dimensions.");
        TensorOps.RequireDistinct(input, output);
        TensorOps.RequireDistinct(bias, output);
        Compute(cpu, input, _panels, bias, output, rows, Inner, Columns, true, ct);
    }

    /// <summary>Compute the first maximum of each rounded Softmax row without storing the probability plane.</summary>
    /// <param name="skipZeroClassScore">When class 0 wins, leave its score at zero. Useful for blank tokens.</param>
    public void Top1(CpuKernelDispatch cpu, ReadOnlySpan<float> a, ReadOnlySpan<float> bias,
        Span<float> scratch, Span<int> indices, Span<float> scores, CancellationToken ct = default, bool skipZeroClassScore = false)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        int rows = indices.Length;
        if (a.Length != TensorOps.ElementCount(rows, Inner) || bias.Length != Columns || scores.Length != rows ||
            scratch.Length < Math.Min(rows, Rows) * Columns) throw new ArgumentException("Top1 dimensions.");
        var ids = MemoryMarshal.Cast<int, float>(indices);
        TensorOps.RequireDistinct(a, scratch);
        TensorOps.RequireDistinct(bias, scratch);
        TensorOps.RequireDistinct(a, scores);
        TensorOps.RequireDistinct(bias, scores);
        TensorOps.RequireDistinct(a, ids);
        TensorOps.RequireDistinct(bias, ids);
        TensorOps.RequireDistinct(scratch, scores);
        TensorOps.RequireDistinct(scratch, ids);
        TensorOps.RequireDistinct(ids, scores);
        ct.ThrowIfCancellationRequested();
        int tileRows = cpu.UsesFp32Fma && scratch.Length / Columns >= FastTileRows
            ? FastTileRows : Rows;
        for (int r = 0; r < rows;)
        {
            int batch = Math.Min(tileRows, rows - r);
            Compute(cpu, a.Slice(r * Inner, batch * Inner), _panels, bias, scratch, batch, Inner, Columns, true, ct);
            for (int i = 0; i < batch; i++)
            {
                var row = scratch.Slice(i * Columns, Columns);
                float max = RowSoftmax.Maximum(row, cpu.Mode == CpuKernelMode.Avx2, ct);
                if (skipZeroClassScore && row[0] == max)
                {
                    indices[r + i] = 0;
                    scores[r + i] = 0;
                    continue;
                }
                double sum = cpu.UsesFp32Fma
                    ? RowSoftmax.SumFast(row, max, ct)
                    : RowSoftmax.Sum(row, max, false, ct);
                float score = (float)(1 / sum);
                bool strictTieSum = !cpu.UsesFp32Fma;
                int best = 0;
                if (cpu.Mode == CpuKernelMode.Avx2)
                {
                    var limit = Vector256.Create(max - 1e-6f);
                    while (best <= row.Length - 8 && Vector256.LessThanAll(Vector256.Create(row.Slice(best, 8)), limit))
                    {
                        if ((best & 2047) == 0) ct.ThrowIfCancellationRequested();
                        best += 8;
                    }
                }
                while (row[best] != max)
                {
                    double gap = (double)max - row[best];
                    if (gap <= 1e-6)
                    {
                        if (!strictTieSum)
                        {
                            sum = RowSoftmax.Sum(row, max, true, ct);
                            score = (float)(1 / sum);
                            strictTieSum = true;
                        }
                        if ((float)(Math.Exp(-gap) / sum) >= score) break;
                    }
                    if ((best & 2047) == 0) ct.ThrowIfCancellationRequested();
                    best++;
                }
                indices[r + i] = best;
                scores[r + i] = skipZeroClassScore && best == 0 ? 0 : score;
            }
            r += batch;
        }
        ct.ThrowIfCancellationRequested();
    }

    internal static void Compute(CpuKernelDispatch cpu, ReadOnlySpan<float> a, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> y, int m, int k, int n, bool packed, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (m == 0 || n == 0) return;
        // Only amortize expansion on wide projections. The inner dimension
        // cap bounds the work between cancellation checks to one 4x8 tile.
        int j = 0;
        if (packed && m == Rows && n >= 256 && k is > 0 and <= 256 &&
            y.Length - Rows * n >= 2 * Rows * k && cpu.UsesFma && !cpu.UsesFp32Fma &&
            Avx2.IsSupported && Fma.IsSupported)
            j = ProjectPanels(a, weights, bias, y, k, n, cpu.AllowAvx512, ct);
        for (; j < n;)
        {
            int width = Math.Min(Width, n - j);
            int stride = packed ? width : n;
            int start = packed ? j * k : j;
            int i = 0;
            if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported && width == Width && k != 0)
            {
                if (cpu.UsesFp32Fma)
                {
                    for (; i <= m - FastTileRows; i += FastTileRows)
                    {
                        ct.ThrowIfCancellationRequested();
                        FloatTile<EightRows>(a[(i * k)..], weights[start..], bias[j..], y[(i * n + j)..], k, n, stride, ct);
                    }
                }
                for (; i <= m - Rows; i += Rows)
                {
                    ct.ThrowIfCancellationRequested();
                    if (cpu.UsesFp32Fma)
                        FloatTile<FourRows>(a[(i * k)..], weights[start..], bias[j..], y[(i * n + j)..], k, n, stride, ct);
                    else if (cpu.UsesFma)
                        Tile<Fused>(a[(i * k)..], weights[start..], bias[j..], y[(i * n + j)..], k, n, stride, ct);
                    else
                        Tile<Separate>(a[(i * k)..], weights[start..], bias[j..], y[(i * n + j)..], k, n, stride, ct);
                }
            }
            for (; i < m; i++)
            {
                ct.ThrowIfCancellationRequested();
                for (int c = 0; c < width; c++)
                {
                    double sum = 0;
                    for (int p = 0; p < k; p++)
                    {
                        if ((p & 255) == 0) ct.ThrowIfCancellationRequested();
                        sum += (double)a[i * k + p] * weights[start + p * stride + c];
                    }
                    y[i * n + j + c] = (float)(sum + bias[j + c]);
                }
            }
            j += width;
        }
    }

    // Reuse four expanded inputs over all complete eight-column panels.
    // The caller supplies the temporary region after the four logit rows.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int ProjectPanels(ReadOnlySpan<float> a, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> y, int k, int n, bool wide, CancellationToken ct)
    {
        var expanded = MemoryMarshal.Cast<float, double>(y[(Rows * n)..]);
        ref double src = ref MemoryMarshal.GetReference(expanded);
        for (int i = 0; i < Rows * k; i += 4)
            Avx.ConvertToVector256Double(Vector128.Create(a.Slice(i, 4))).StoreUnsafe(ref src, (nuint)i);

        ref float w = ref MemoryMarshal.GetReference(weights);
        int j = 0;
        for (; j <= n - Width; j += Width)
        {
            ct.ThrowIfCancellationRequested();
            ref float panel = ref Unsafe.Add(ref w, j * k);
            if (wide && Avx512F.IsSupported)
            {
                var a0 = Vector512<double>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
                for (int p = 0; p < k; p++)
                {
                    var v = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref panel, (nuint)(p * Width)));
                    a0 = Avx512F.FusedMultiplyAdd(Vector512.Create(Unsafe.Add(ref src, p)), v, a0);
                    a1 = Avx512F.FusedMultiplyAdd(Vector512.Create(Unsafe.Add(ref src, p + k)), v, a1);
                    a2 = Avx512F.FusedMultiplyAdd(Vector512.Create(Unsafe.Add(ref src, p + 2 * k)), v, a2);
                    a3 = Avx512F.FusedMultiplyAdd(Vector512.Create(Unsafe.Add(ref src, p + 3 * k)), v, a3);
                }
                var b = Avx512F.ConvertToVector512Double(Vector256.Create(bias.Slice(j, Width)));
                Avx512F.ConvertToVector256Single(a0 + b).CopyTo(y[j..]);
                Avx512F.ConvertToVector256Single(a1 + b).CopyTo(y[(n + j)..]);
                Avx512F.ConvertToVector256Single(a2 + b).CopyTo(y[(2 * n + j)..]);
                Avx512F.ConvertToVector256Single(a3 + b).CopyTo(y[(3 * n + j)..]);
            }
            else
            {
                var lo0 = Vector256<double>.Zero; var hi0 = lo0;
                var lo1 = Vector256<double>.Zero; var hi1 = lo1;
                var lo2 = Vector256<double>.Zero; var hi2 = lo2;
                var lo3 = Vector256<double>.Zero; var hi3 = lo3;
                for (int p = 0; p < k; p++)
                {
                    var left = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref panel, (nuint)(p * Width)));
                    var right = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref panel, (nuint)(p * Width + 4)));
                    Accumulate<Fused>(ref lo0, ref hi0, left, right, Vector256.Create(Unsafe.Add(ref src, p)));
                    Accumulate<Fused>(ref lo1, ref hi1, left, right, Vector256.Create(Unsafe.Add(ref src, p + k)));
                    Accumulate<Fused>(ref lo2, ref hi2, left, right, Vector256.Create(Unsafe.Add(ref src, p + 2 * k)));
                    Accumulate<Fused>(ref lo3, ref hi3, left, right, Vector256.Create(Unsafe.Add(ref src, p + 3 * k)));
                }
                var b0 = Avx.ConvertToVector256Double(Vector128.Create(bias.Slice(j, 4)));
                var b1 = Avx.ConvertToVector256Double(Vector128.Create(bias.Slice(j + 4, 4)));
                Store(y[j..], lo0 + b0, hi0 + b1);
                Store(y[(n + j)..], lo1 + b0, hi1 + b1);
                Store(y[(2 * n + j)..], lo2 + b0, hi2 + b1);
                Store(y[(3 * n + j)..], lo3 + b0, hi3 + b1);
            }
        }
        return j;
    }

    private readonly struct EightRows;
    private readonly struct FourRows;

    private static void FloatTile<T>(ReadOnlySpan<float> a, ReadOnlySpan<float> w, ReadOnlySpan<float> b,
        Span<float> y, int k, int n, int stride, CancellationToken ct) where T : struct
    {
        ref float src = ref MemoryMarshal.GetReference(a);
        ref float weights = ref MemoryMarshal.GetReference(w);
        var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
        var a4 = a0; var a5 = a0; var a6 = a0; var a7 = a0;
        ref float row1 = ref Unsafe.Add(ref src, k);
        ref float row2 = ref Unsafe.Add(ref src, 2 * k);
        ref float row3 = ref Unsafe.Add(ref src, 3 * k);
        ref float row4 = ref Unsafe.Add(ref src, typeof(T) == typeof(EightRows) ? 4 * k : 0);
        ref float row5 = ref Unsafe.Add(ref src, typeof(T) == typeof(EightRows) ? 5 * k : 0);
        ref float row6 = ref Unsafe.Add(ref src, typeof(T) == typeof(EightRows) ? 6 * k : 0);
        ref float row7 = ref Unsafe.Add(ref src, typeof(T) == typeof(EightRows) ? 7 * k : 0);
        for (nint p = 0; p < k; p++)
        {
            if ((p & 511) == 0) ct.ThrowIfCancellationRequested();
            var v = Vector256.LoadUnsafe(ref weights, (nuint)(p * stride));
            a0 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref src, p)), v, a0);
            a1 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row1, p)), v, a1);
            a2 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row2, p)), v, a2);
            a3 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row3, p)), v, a3);
            if (typeof(T) == typeof(EightRows))
            {
                a4 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row4, p)), v, a4);
                a5 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row5, p)), v, a5);
                a6 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row6, p)), v, a6);
                a7 = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref row7, p)), v, a7);
            }
        }
        var bias = Vector256.Create(b[..8]);
        (a0 + bias).CopyTo(y); (a1 + bias).CopyTo(y[n..]);
        (a2 + bias).CopyTo(y[(2 * n)..]); (a3 + bias).CopyTo(y[(3 * n)..]);
        if (typeof(T) == typeof(FourRows)) return;
        (a4 + bias).CopyTo(y[(4 * n)..]); (a5 + bias).CopyTo(y[(5 * n)..]);
        (a6 + bias).CopyTo(y[(6 * n)..]); (a7 + bias).CopyTo(y[(7 * n)..]);
    }

    // Unpacked attention matrices. Overlap the final eight columns for narrow heads.
    // Keep double accumulation even under FP32 policy to preserve the attention scores.
    internal static void MultiplyRows(CpuKernelDispatch cpu, ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> y, int m, int k, int n, CancellationToken ct)
    {
        for (int j = 0; ; j += Width)
        {
            int column = Math.Min(j, n - Width);
            for (int i = 0; i < m; i += Rows)
            {
                ct.ThrowIfCancellationRequested();
                var src = a[(i * k)..];
                var dst = y[(i * n + column)..];
                if (cpu.UsesFma)
                    Tile<Fused>(src, b[column..], default, dst, k, n, n, ct);
                else
                    Tile<Separate>(src, b[column..], default, dst, k, n, n, ct);
            }
            if (column == n - Width) break;
        }
    }

    private readonly struct Fused;
    private readonly struct Separate;

    // One OCR projection invokes this microkernel thousands of times per line.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile<T>(ReadOnlySpan<float> a, ReadOnlySpan<float> w, ReadOnlySpan<float> b,
        Span<float> y, int k, int n, int stride, CancellationToken ct) where T : struct
    {
        ref float src = ref MemoryMarshal.GetReference(a);
        ref float weights = ref MemoryMarshal.GetReference(w);
        var lo0 = Vector256<double>.Zero; var hi0 = lo0;
        var lo1 = lo0; var hi1 = lo0;
        var lo2 = lo0; var hi2 = lo0;
        var lo3 = lo0; var hi3 = lo0;
        for (int p = 0; p < k; p++)
        {
            if ((p & 255) == 0) ct.ThrowIfCancellationRequested();
            var left = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref weights, (nuint)(p * stride)));
            var right = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref weights, (nuint)(p * stride + 4)));
            Accumulate<T>(ref lo0, ref hi0, left, right, Unsafe.Add(ref src, p));
            Accumulate<T>(ref lo1, ref hi1, left, right, Unsafe.Add(ref src, p + k));
            Accumulate<T>(ref lo2, ref hi2, left, right, Unsafe.Add(ref src, p + 2 * k));
            Accumulate<T>(ref lo3, ref hi3, left, right, Unsafe.Add(ref src, p + 3 * k));
        }
        var b0 = b.IsEmpty ? default : Avx.ConvertToVector256Double(Vector128.Create(b[..4]));
        var b1 = b.IsEmpty ? default : Avx.ConvertToVector256Double(Vector128.Create(b.Slice(4, 4)));
        Store(y, lo0 + b0, hi0 + b1);
        Store(y[n..], lo1 + b0, hi1 + b1);
        Store(y[(2*n)..], lo2 + b0, hi2 + b1);
        Store(y[(3*n)..], lo3 + b0, hi3 + b1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate<T>(ref Vector256<double> lo, ref Vector256<double> hi,
        Vector256<double> left, Vector256<double> right, float value) where T : struct
    {
        Accumulate<T>(ref lo, ref hi, left, right, Avx.ConvertToVector256Double(Vector128.Create(value)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate<T>(ref Vector256<double> lo, ref Vector256<double> hi,
        Vector256<double> left, Vector256<double> right, Vector256<double> x) where T : struct
    {
        lo = typeof(T) == typeof(Fused) && Fma.IsSupported ? Fma.MultiplyAdd(x, left, lo) : lo + x * left;
        hi = typeof(T) == typeof(Fused) && Fma.IsSupported ? Fma.MultiplyAdd(x, right, hi) : hi + x * right;
    }

    private static void Store(Span<float> row, Vector256<double> lo, Vector256<double> hi)
    {
        Avx.ConvertToVector128Single(lo).CopyTo(row);
        Avx.ConvertToVector128Single(hi).CopyTo(row[4..]);
    }
}
