using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// Each worker owns contiguous FFN rows and private bias scratch.
internal sealed class BertParallelActivation(CpuScheduler scheduler, CpuKernelDispatch cpu, int threads,
    Func<IThreadPoolWorkItem, bool>? queue, bool shortJoin = false)
    : SpareCpuWork(scheduler, threads, queue, shortJoin)
{
    private int _width;
    private bool _fastGelu;
    private nint _ff, _bias;
    private int _rows, _next;
    private CancellationToken _token;

    internal unsafe bool TryRun(Span<float> ff, ReadOnlySpan<float> bias, int rows, CancellationToken ct, bool fastGelu)
    {
        int workers = AvailableWorkers;
        if (workers < 2 || rows < 8) return false;
        if (bias.Length is not (1536 or 2048)) return false;
        if (ff.Length != (long)rows * bias.Length || bias.Overlaps(ff))
            throw new ArgumentException("Invalid encoder activation buffers.");
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* x = ff, b = bias)
        {
            _ff = (nint)x;
            _bias = (nint)b;
            _rows = rows;
            _width = bias.Length;
            _fastGelu = fastGelu;
            _next = 0;
            _token = ct;
            try { RunWorkers(workers); }
            finally
            {
                _ff = _bias = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        int width = _width;
        // Drain takes one complete row at a time, even when the serial panel holds four.
        Span<float> scratch = stackalloc float[width];
        while (!Failed)
        {
            int row = Interlocked.Increment(ref _next) - 1;
            if (row >= _rows) return;
            BertWorkspace.Activate(cpu, new Span<float>((float*)_ff + row * width, width),
                new ReadOnlySpan<float>((void*)_bias, width), scratch, 1, _token, _fastGelu);
        }
    }
}
