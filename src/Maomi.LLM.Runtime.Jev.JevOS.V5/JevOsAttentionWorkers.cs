using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal sealed class JevOsAttentionWorkers(CpuScheduler scheduler)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private nint _query, _keys, _values, _output;
    private int _queries, _total, _next;
    private CancellationToken _token;

    internal unsafe void Run(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int queries, int total, CancellationToken ct)
    {
        int workers = AvailableWorkers;
        if (workers < 2)
        {
            RunSerial(query, keys, values, output, queries, total, ct);
            return;
        }
        if (query.Length != queries * JevOsProfile.Heads * JevOsProfile.HeadWidth || output.Length != query.Length ||
            keys.Length != total * JevOsProfile.KvHeads * JevOsProfile.HeadWidth || values.Length != keys.Length ||
            query.Overlaps(output) || keys.Overlaps(output) || values.Overlaps(output))
            throw new ArgumentException("Invalid JevOS attention buffers.");
        Enter();
        fixed (float* q = query, k = keys, v = values, result = output)
        {
            _query = (nint)q;
            _keys = (nint)k;
            _values = (nint)v;
            _output = (nint)result;
            _queries = queries;
            _total = total;
            _next = 0;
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
    }

    internal static void RunSerial(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int queries, int total, CancellationToken ct)
    {
        for (int block = 0; block < JevOsAttention.BlockCount(queries); block++)
            JevOsAttention.RunBlock(query, keys, values, output, queries, total, block, ct);
    }

    protected override unsafe void Drain()
    {
        using var placement = new PerformanceCoreScope();
        int n = _queries * JevOsProfile.Heads * JevOsProfile.HeadWidth;
        int kv = _total * JevOsProfile.KvHeads * JevOsProfile.HeadWidth;
        while (!Failed)
        {
            int block = Interlocked.Increment(ref _next) - 1;
            if (block >= JevOsAttention.BlockCount(_queries)) return;
            JevOsAttention.RunBlock(new((void*)_query, n), new((void*)_keys, kv), new((void*)_values, kv),
                new((void*)_output, n), _queries, _total, block, _token);
        }
    }
}
