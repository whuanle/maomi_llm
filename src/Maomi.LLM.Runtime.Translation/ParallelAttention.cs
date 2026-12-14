using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation;

// Q and the output are token-major. Each worker sees a contiguous subset of
// queries and the complete immutable KV prefix. The model supplies its own
// masking, reduction and rounding, just as for single-worker inference.
internal delegate void AttentionRows(CpuKernelDispatch kernels, ReadOnlySpan<float> query,
    ReadOnlySpan<float> keys, ReadOnlySpan<float> values, Span<float> output, Span<float> scores,
    int rows, int past, CancellationToken ct);

internal sealed class ParallelAttention(CpuScheduler scheduler, int threads, CpuKernelDispatch kernels,
    AttentionRows compute, Func<IThreadPoolWorkItem, bool>? queueOverride = null)
    : SpareCpuWork(scheduler, threads, queueOverride)
{
    private nint _query, _keys, _values, _output;
    private int _width, _total, _kvLength, _past, _remaining, _chunk;
    private CancellationToken _token;

    internal unsafe bool TryRun(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int rows, int total, CancellationToken ct)
    {
        if (rows < 16) return false;
        int workers = AvailableWorkers;
        if (workers < 2) return false;
        if (rows > 513 || total < rows || total > 671 || query.Length != rows * 2048 ||
            output.Length != query.Length || keys.Length != values.Length ||
            (keys.Length != total * 128 && keys.Length != total * 512) ||
            output.Overlaps(query) || output.Overlaps(keys) || output.Overlaps(values))
            throw new ArgumentException("Invalid causal attention layout.");

        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* q = query, k = keys, v = values, y = output)
        {
            _query = (nint)q;
            _keys = (nint)k;
            _values = (nint)v;
            _output = (nint)y;
            _width = query.Length / rows;
            _kvLength = keys.Length;
            _total = total;
            _past = total - rows;
            _remaining = rows;
            _chunk = Math.Clamp(rows / workers / 8, 1, 8);
            _token = ct;
            try { RunWorkers(workers); }
            finally
            {
                _query = _keys = _values = _output = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        // The last causal rows attend to more keys. Claim these expensive
        // rows first. Only the calling worker owns its score scratch (<= 2684 B).
        Span<float> scores = stackalloc float[_total];
        while (!Failed)
        {
            int end = Interlocked.Add(ref _remaining, -_chunk) + _chunk;
            if (end <= 0) return;
            int first = Math.Max(0, end - _chunk);
            int offset = first * _width, length = (end - first) * _width;
            _token.ThrowIfCancellationRequested();
            compute(kernels, new((float*)_query + offset, length), new((void*)_keys, _kvLength),
                new((void*)_values, _kvLength), new((float*)_output + offset, length),
                scores, end - first, _past + first, _token);
        }
    }
}
