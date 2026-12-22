using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// Partition each sequence by head. A single long state can dominate the
// quadratic work even when several short candidates share its projection.
internal sealed class VerdictAttentionWorkers(CpuScheduler scheduler, CpuKernelDispatch cpu)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private nint _matrix, _work, _offsets;
    private int _block, _count, _next, _partitions, _worker;
    private CancellationToken _token;

    internal unsafe bool TryRun(Span<float> matrix, Span<float> work, ReadOnlySpan<int[]> sequences, CancellationToken ct)
    {
        int degree = AvailableWorkers;
        if (degree < 2) return false;
        Span<int> offsets = stackalloc int[sequences.Length + 1];
        offsets[0] = 0;
        for (int i = 0; i < sequences.Length; i++)
        {
            if (sequences[i].Length < 4) return false;
            offsets[i + 1] = offsets[i] + sequences[i].Length * 384;
        }
        if (offsets[^1] != work.Length || matrix.Length != 4 * work.Length || matrix.Overlaps(work))
            throw new ArgumentException("Invalid Verdict attention partitions.");

        Enter();
        fixed (float* data = matrix, temp = work)
        fixed (int* parts = offsets)
        {
            _matrix = (nint)data;
            _work = (nint)temp;
            _offsets = (nint)parts;
            _block = work.Length;
            _count = sequences.Length;
            _partitions = degree;
            _worker = 0;
            _next = 0;
            _token = ct;
            try { RunWorkers(degree); }
            finally
            {
                _matrix = _work = _offsets = 0;
                _token = default;
                Exit();
            }
        }
        VerdictAttention.CheckFinite(matrix[(3 * _block)..], ct);
        return true;
    }

    protected override unsafe void Drain()
    {
        // Each worker owns its packing space while it pulls individual heads.
        // A delayed helper can pick up unfinished heads of a long sequence.
        int worker = Interlocked.Increment(ref _worker) - 1;
        if (worker >= _partitions) return;
        using var placement = new PerformanceCoreScope();
        var matrix = new Span<float>((void*)_matrix, 4 * _block);
        var work = new Span<float>((void*)_work, _block);
        var offsets = new ReadOnlySpan<int>((void*)_offsets, _count + 1);
        while (!Failed)
        {
            int job = Interlocked.Increment(ref _next) - 1;
            if (job >= _count * 12) return;
            int index = Math.DivRem(job, 12, out int head);
            int start = offsets[index], length = offsets[index + 1] - start;
            int scratch = length / _partitions;
            VerdictAttention.RunHeads(cpu, matrix.Slice(start, length), matrix.Slice(_block + start, length),
                matrix.Slice(2 * _block + start, length), matrix.Slice(3 * _block + start, length),
                work.Slice(start + worker * scratch, scratch), length / 384, head, 1, _token);
        }
    }
}
