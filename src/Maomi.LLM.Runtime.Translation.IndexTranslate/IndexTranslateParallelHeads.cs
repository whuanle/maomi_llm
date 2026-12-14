using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// The tile used to decode convolution weights has expired. Each group owns
// one slice of it, and writes only its own heads of each token and state.
internal sealed class IndexTranslateParallelHeads(CpuScheduler scheduler, int threads, CpuKernelDispatch kernels,
    Func<IThreadPoolWorkItem, bool>? queueOverride = null)
    : SpareCpuWork(scheduler, Math.Min(threads, 4), queueOverride)
{
    private int _rows, _groups, _next;
    private CancellationToken _token;
    private nint _mixed, _decay, _beta, _output, _states, _scratch;

    internal bool TryChunk(ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay, ReadOnlySpan<float> beta,
        Span<float> output, Span<float> states, Span<float> scratch, int rows, CancellationToken ct)
        => rows >= 4 && TryRun(mixed, decay, beta, output, states, scratch, rows, ct);

    internal bool TryRecurrent(ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay, ReadOnlySpan<float> beta,
        Span<float> output, Span<float> states, CancellationToken ct)
        => TryRun(mixed, decay, beta, output, states, default, 1, ct);

    private unsafe bool TryRun(ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay, ReadOnlySpan<float> beta,
        Span<float> output, Span<float> states, Span<float> scratch, int rows, CancellationToken ct)
    {
        int groups = AvailableWorkers;
        if (groups < 2) return false;
        if (rows > IndexTranslateBuffers.Rows || mixed.Length != rows * 6144 ||
            decay.Length != rows * 16 || beta.Length != rows * 16 || output.Length != rows * 2048 ||
            states.Length != 16 * 128 * 128 || (rows != 1 && scratch.Length < groups * IndexTranslateBuffers.HeadScratch) ||
            output.Overlaps(states) || output.Overlaps(scratch) || states.Overlaps(scratch) ||
            Aliases(mixed, output, states, scratch) || Aliases(decay, output, states, scratch) ||
            Aliases(beta, output, states, scratch))
            throw new ArgumentException("Invalid IndexTranslate head buffers.");
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* x = mixed, g = decay, b = beta, y = output, s = states, t = scratch)
        {
            _mixed = (nint)x; _decay = (nint)g; _beta = (nint)b;
            _output = (nint)y; _states = (nint)s; _scratch = (nint)t;
            _rows = rows; _groups = groups; _next = 0; _token = ct;
            try { RunWorkers(groups); }
            finally
            {
                _mixed = _decay = _beta = _output = _states = _scratch = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    private static bool Aliases(ReadOnlySpan<float> x, Span<float> y, Span<float> state, Span<float> scratch)
        => x.Overlaps(y) || x.Overlaps(state) || x.Overlaps(scratch);

    protected override unsafe void Drain()
    {
        const int size = IndexTranslateBuffers.HeadScratch;
        while (!Failed)
        {
            int i = Interlocked.Increment(ref _next) - 1;
            if (i >= _groups) return;
            if (_rows == 1)
            {
                IndexTranslateModel.RecurrentHeads(kernels, new((void*)_mixed, 6144),
                    new((void*)_decay, 16), new((void*)_beta, 16), new((void*)_output, 2048),
                    new((void*)_states, 16 * 128 * 128), i * 16 / _groups, (i + 1) * 16 / _groups, _token);
                continue;
            }
            IndexTranslateModel.ChunkHeads(kernels, new((void*)_mixed, _rows * 6144),
                new((void*)_decay, _rows * 16), new((void*)_beta, _rows * 16),
                new((void*)_output, _rows * 2048), new((void*)_states, 16 * 128 * 128),
                new((float*)_scratch + i * size, size), _rows, i * 16 / _groups, (i + 1) * 16 / _groups, _token);
        }
    }
}
