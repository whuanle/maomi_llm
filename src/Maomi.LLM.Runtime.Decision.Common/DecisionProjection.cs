using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Decision;

// Both encoders store token-major inputs. Partition whole three-row tiles
// so each worker uses the same contiguous BF16 or FP32 kernel as the owner.
internal sealed class DecisionProjection(CpuScheduler scheduler, CpuKernelDispatch cpu)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private nint _weights, _input, _output;
    private int _bytes, _width, _columns, _rows, _next, _chunk;
    private bool _bf16;
    private CancellationToken _token;

    internal unsafe bool TryRun(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, bool bf16, CancellationToken ct)
    {
        if (rows < 9 || width is not (384 or 1152 or 1536) || columns is not (384 or 1152 or 1536 or 2304))
            return false;
        int workers = Math.Min(AvailableWorkers, rows / 3);
        if (workers <= 1) return false;
        if (input.Length != (long)rows * width || output.Length != (long)rows * columns ||
            weights.Length != width * columns * (bf16 ? 2 : 4) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output))) throw new ArgumentException("Invalid decision projection.");
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (byte* w = weights)
        fixed (float* x = input, y = output)
        {
            _weights = (nint)w; _input = (nint)x; _output = (nint)y;
            _bytes = weights.Length; _width = width; _columns = columns; _rows = rows;
            _token = ct; _bf16 = bf16; _next = 0;
            _chunk = 3 * Math.Max(1, rows / (workers * 6));
            try { RunWorkers(workers); }
            finally
            {
                _weights = _input = _output = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        var weights = new ReadOnlySpan<byte>((void*)_weights, _bytes);
        while (!Failed)
        {
            int start = Interlocked.Add(ref _next, _chunk) - _chunk;
            if (start >= _rows) return;
            int count = Math.Min(_rows - start, _chunk);
            var x = new ReadOnlySpan<float>((float*)_input + start * _width, count * _width);
            var y = new Span<float>((float*)_output + start * _columns, count * _columns);
            bool ok = _bf16 ? MappedLinear.TryBFloat16(cpu, weights, x, y, count, false, _token)
                : MappedLinear.TryFloat32(cpu, weights, x, y, count, _token);
            if (!ok) throw new InvalidOperationException("Unsupported decision projection tile.");
        }
    }
}
