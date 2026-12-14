using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

// One dispatcher per operation. The owner retains the workspace/tensor borrow
// until every worker that acquired a spare CPU permit has finished.
internal sealed class OxrProjection(CpuKernelDispatch cpu, CpuScheduler scheduler) : SpareCpuWork(scheduler, 6)
{
    private const int BlockRows = 24;
    private nint _weights, _input, _output;
    private int _rows, _columns, _width, _ws, _xs, _ys, _next;
    private CancellationToken _ct;
    internal CpuKernelDispatch Cpu => cpu;

    internal unsafe void Gemm(ReadOnlyMatrixView w, ReadOnlyMatrixView x, MatrixView y, CancellationToken ct)
    {
        if (!cpu.UsesFma || !Fma.IsSupported || !Avx2.IsSupported || w.Columns == 0 ||
            w.Columns % 8 != 0 || w.Rows % 4 != 0 || w.Rows == 0 || x.Rows < 3)
        {
            cpu.Gemm(w, x, y, ct);
            return;
        }
        if (x.Columns != w.Columns || x.Rows != y.Rows || w.Rows != y.Columns ||
            w.Data.Overlaps(y.Data) || x.Data.Overlaps(y.Data))
            throw new ArgumentException("Invalid OXR matrix layout.");
        ct.ThrowIfCancellationRequested();
        int degree = x.Rows >= 2 * BlockRows && (long)x.Rows * w.Columns * w.Rows >= 4 * 1024 * 1024
            ? Math.Min(AvailableWorkers, (x.Rows + BlockRows - 1) / BlockRows) : 1;
        if (degree <= 1)
        {
            for (int row = 0; row < x.Rows; row += BlockRows)
                Multiply(w, x, y, row, Math.Min(row + BlockRows, x.Rows), ct);
            return;
        }
        Enter();
        fixed (float* weights = w.Data, input = x.Data, output = y.Data)
        {
            _weights = (nint)weights; _input = (nint)input; _output = (nint)output;
            _rows = x.Rows; _columns = w.Rows; _width = w.Columns;
            _ws = w.RowStride; _xs = x.RowStride; _ys = y.RowStride;
            _next = 0; _ct = ct;
            try { RunWorkers(degree); }
            finally
            {
                _weights = _input = _output = 0;
                _ct = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    protected override unsafe void Drain()
    {
        // Only reconstruct the exact validated extents, excluding final-row padding.
        var w = new ReadOnlyMatrixView(new((void*)_weights, (_columns - 1) * _ws + _width), _columns, _width, _ws);
        var x = new ReadOnlyMatrixView(new((void*)_input, (_rows - 1) * _xs + _width), _rows, _width, _xs);
        var y = new MatrixView(new((void*)_output, (_rows - 1) * _ys + _columns), _rows, _columns, _ys);
        while (!Failed)
        {
            int row = Interlocked.Add(ref _next, BlockRows) - BlockRows;
            if (row >= _rows) return;
            Multiply(w, x, y, row, Math.Min(row + BlockRows, _rows), _ct);
        }
    }

    private static void Multiply(ReadOnlyMatrixView w, ReadOnlyMatrixView x, MatrixView y,
        int first, int end, CancellationToken ct)
    {
        for (int col = 0; col < w.Rows; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            int row = first;
            for (; row <= end - 3; row += 3)
                Tile(w, x, y, row, col);
            for (; row < end; row++)
                for (int j = 0; j < 4; j++)
                    y.Row(row)[col + j] = Maomi.LLM.Runtime.Kernels.X86.Avx2FloatKernels.Dot(w.Row(col + j), x.Row(row), true);
        }
    }

    // The checked matrix views guarantee four complete weight rows and three
    // activation rows. Keep all twelve dot products live for the entire width.
    private static void Tile(ReadOnlyMatrixView w, ReadOnlyMatrixView x, MatrixView y, int row, int col)
    {
        ref float p = ref MemoryMarshal.GetReference(x.Row(row));
        ref float q = ref MemoryMarshal.GetReference(x.Row(row + 1));
        ref float t = ref MemoryMarshal.GetReference(x.Row(row + 2));
        ref float w0 = ref MemoryMarshal.GetReference(w.Row(col));
        ref float w1 = ref MemoryMarshal.GetReference(w.Row(col + 1));
        ref float w2 = ref MemoryMarshal.GetReference(w.Row(col + 2));
        ref float w3 = ref MemoryMarshal.GetReference(w.Row(col + 3));
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (nuint k = 0; k < (nuint)w.Columns; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref p, k);
            var b = Vector256.LoadUnsafe(ref q, k);
            var c = Vector256.LoadUnsafe(ref t, k);
            var v = Vector256.LoadUnsafe(ref w0, k);
            a0 = Fma.MultiplyAdd(v, a, a0);
            b0 = Fma.MultiplyAdd(v, b, b0);
            c0 = Fma.MultiplyAdd(v, c, c0);
            v = Vector256.LoadUnsafe(ref w1, k);
            a1 = Fma.MultiplyAdd(v, a, a1);
            b1 = Fma.MultiplyAdd(v, b, b1);
            c1 = Fma.MultiplyAdd(v, c, c1);
            v = Vector256.LoadUnsafe(ref w2, k);
            a2 = Fma.MultiplyAdd(v, a, a2);
            b2 = Fma.MultiplyAdd(v, b, b2);
            c2 = Fma.MultiplyAdd(v, c, c2);
            v = Vector256.LoadUnsafe(ref w3, k);
            a3 = Fma.MultiplyAdd(v, a, a3);
            b3 = Fma.MultiplyAdd(v, b, b3);
            c3 = Fma.MultiplyAdd(v, c, c3);
        }
        Reduce(a0, a1, a2, a3).CopyTo(y.Row(row)[col..]);
        Reduce(b0, b1, b2, b3).CopyTo(y.Row(row + 1)[col..]);
        Reduce(c0, c1, c2, c3).CopyTo(y.Row(row + 2)[col..]);
    }

    // Transpose four dots before reducing, preserving the original FP32 lane order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Reduce(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x0 = Avx.Shuffle(ab0, cd0, 0x44);
        var x1 = Avx.Shuffle(ab0, cd0, 0xee);
        var x2 = Avx.Shuffle(ab1, cd1, 0x44);
        var x3 = Avx.Shuffle(ab1, cd1, 0xee);
        return Vector128<float>.Zero + x0.GetLower() + x1.GetLower() + x2.GetLower() + x3.GetLower()
            + x0.GetUpper() + x1.GetUpper() + x2.GetUpper() + x3.GetUpper();
    }
}
