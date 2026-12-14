using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation;

// Only instantiated for AVX2/FMA. PLaMo and IndexTranslate accumulate
// 256-wide F32 partials in F64. Hunyuan reduces the entire row at once.
internal sealed class Bf16ParallelProjection(CpuScheduler scheduler, int threads, bool segmented,
    Func<IThreadPoolWorkItem, bool>? queueOverride = null, int minimumMacs = 4 * 1024 * 1024)
    : ParallelProjection(scheduler, threads, queueOverride)
{
    internal bool TryProject(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct)
    {
        if (rows is < 1 or > 513) return false;
        int width = input.Length / rows;
        if (width is not (1536 or 2048 or 6144)) return false;
        return Dispatch(weights, default, input, output, rows, false, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        if (_up == 0)
        {
            Bf16Projection.ProjectColumns(weights, input, output, rows, stride, count, segmented, ct);
            return;
        }
        GateColumns(weights, input, output, rows, stride, count, ct);
    }

    private const int Intermediate = 6144;
    private int _dispatching, _upBytes;
    private nint _up;
    private bool _reciprocal;

    // Gate and up have matching columns. The owner borrows the tensors
    // synchronously and joins every worker before either mapping is released.
    internal bool TryFeedForward(InferenceContext context, int gate, int up, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool reciprocal, CancellationToken ct)
    {
        if (rows is < 1 or > 513 || AvailableWorkers < 2) return false;
        int bytes = checked(input.Length / rows * Intermediate * sizeof(ushort));
        bool used = false;
        context.WithTensorBytes(gate, 0, bytes, static (weights, s) =>
        {
            s.Gate = weights;
            s.Context.WithTensorBytes(s.Up, s.Offset, weights.Length, static (other, state) =>
                state.Used = state.Owner.TryGated(state.Gate, other, state.Input, state.Output,
                    state.Rows, state.Reciprocal, state.Token), s);
        }, new Borrow(this, context, up, gate == up ? bytes : 0, input, output, rows, reciprocal, ct, ref used));
        return used;
    }

    internal ref struct Borrow(Bf16ParallelProjection owner, InferenceContext context, int up, int offset,
        ReadOnlySpan<float> input, Span<float> output, int rows, bool reciprocal, CancellationToken token, ref bool used)
    {
        internal readonly Bf16ParallelProjection Owner = owner;
        internal readonly InferenceContext Context = context;
        internal readonly int Up = up, Offset = offset, Rows = rows;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly CancellationToken Token = token;
        internal readonly bool Reciprocal = reciprocal;
        internal readonly ref bool Used = ref used;
        internal ReadOnlySpan<byte> Gate;
    }

    internal bool TryGated(ReadOnlySpan<byte> gate, ReadOnlySpan<byte> up, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool reciprocal, CancellationToken ct)
    {
        if (rows is < 1 or > 513 || input.Length % rows != 0 || input.Length / rows is not (1536 or 2048) ||
            output.Length != rows * Intermediate || up.Length != gate.Length ||
            gate.Length != input.Length / rows * Intermediate * sizeof(ushort) ||
            up.Overlaps(MemoryMarshal.AsBytes(output))) throw new ArgumentException("Invalid BF16 gate layout.");
        return Dispatch(gate, up, input, output, rows, reciprocal, ct);
    }

    // The base worker guard starts inside TryRun. Protect the additional
    // pointer before publishing it, including against ordinary projections.
    private unsafe bool Dispatch(ReadOnlySpan<byte> weights, ReadOnlySpan<byte> up,
        ReadOnlySpan<float> input, Span<float> output, int rows, bool reciprocal, CancellationToken ct)
    {
        if (Interlocked.Exchange(ref _dispatching, 1) != 0)
            throw new InvalidOperationException("Concurrent BF16 projection.");
        fixed (byte* ptr = up)
        {
            _up = (nint)ptr;
            _upBytes = up.Length;
            _reciprocal = reciprocal;
            try { return TryRun(weights, input, output, rows, input.Length / rows * sizeof(ushort), ct, minimumMacs); }
            finally
            {
                _up = 0;
                _upBytes = 0;
                Volatile.Write(ref _dispatching, 0);
            }
        }
    }

    private unsafe void GateColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int stride, int count, CancellationToken ct)
    {
        // ParallelProjection passes the destination suffix starting at the
        // first column of this partition. Slice within the original up lease.
        int start = rows * stride - output.Length;
        if (stride != Intermediate || count < 4 || count % 4 != 0 || start < 0 || start > stride - count)
            throw new ArgumentException("Invalid gate partition.");
        int rowBytes = input.Length / rows * sizeof(ushort);
        var upWeights = new ReadOnlySpan<byte>((void*)_up, _upBytes).Slice(start * rowBytes, weights.Length);
        // Keep the up scratch within 16 KiB, aligned to four output columns.
        int block = Math.Min(count, (4096 / rows) & ~3);
        Span<float> scratch = stackalloc float[block * rows];
        for (int col = 0; col < count; col += block)
        {
            int n = Math.Min(block, count - col);
            Bf16Projection.ProjectColumns(weights.Slice(col * rowBytes, n * rowBytes), input,
                output[col..], rows, stride, n, segmented, ct);
            Bf16Projection.ProjectColumns(upWeights.Slice(col * rowBytes, n * rowBytes), input,
                scratch, rows, n, n, segmented, ct);
            for (int r = 0; r < rows; r++)
            {
                if ((r & 15) == 0) ct.ThrowIfCancellationRequested();
                var gate = output.Slice(r * stride + col, n);
                var up = scratch.Slice(r * n, n);
                for (int j = 0; j < n; j++)
                {
                    float x = gate[j];
                    float divisor = 1f + MathF.Exp(-x);
                    gate[j] = (_reciprocal ? x * (1f / divisor) : x / divisor) * up[j];
                }
            }
        }
    }
}
