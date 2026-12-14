using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models;

internal readonly record struct JevHeads(int Count, int KvCount, int Width, bool Causal);

// Synchronous, operation-local borrows. The owner may finish every chunk if
// competing requests consume the spare permits before the callbacks arrive.
internal sealed class JevHeadWork(CpuScheduler scheduler, CpuKernelDispatch cpu, JevHeads shape, int threads = 4)
    : SpareCpuWork(scheduler, Math.Min(threads, scheduler.MaxConcurrency))
{
    private nint _q, _k, _v, _output;
    private int _queries, _total, _next, _end, _step;
    private CancellationToken _token;

    internal bool TryAttention(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int queries, int total, CancellationToken ct)
    {
        if (queries < 12) return false;
        if (total < queries || total > 1024 || shape.Count is < 1 or > 32 ||
            shape.KvCount < 1 || shape.Count % shape.KvCount != 0 || shape.Width is not (32 or 64 or 128) || q.Length != queries * shape.Count * shape.Width ||
            k.Length != total * shape.KvCount * shape.Width || v.Length != k.Length || output.Length != q.Length ||
            output.Overlaps(q) || output.Overlaps(k) || output.Overlaps(v)) throw new ArgumentException("Invalid attention panel.");
        return Run(q, k, v, output, queries, total, ct);
    }

    private unsafe bool Run(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> output,
        int queries, int total, CancellationToken ct)
    {
        int workers = AvailableWorkers;
        if (workers < 2) return false;
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* qp = q, kp = k, vp = v, op = output)
        {
            _q = (nint)qp; _k = (nint)kp; _v = (nint)vp; _output = (nint)op;
            _queries = queries; _total = total; _token = ct;
            _next = 0;
            _end = shape.Count;
            _step = Math.Max(1, _end / workers / 4);
            try { RunWorkers(workers); }
            finally
            {
                _q = _k = _v = _output = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        Span<float> scores = stackalloc float[_total];
        while (!Failed)
        {
            int start = Interlocked.Add(ref _next, _step) - _step;
            if (start >= _end) return;
            int end = Math.Min(start + _step, _end);
            int qLength = _queries * shape.Count * shape.Width, kLength = _total * shape.KvCount * shape.Width;
            Attention(cpu, shape, new((void*)_q, qLength), new((void*)_k, kLength), new((void*)_v, kLength),
                new((void*)_output, qLength), scores, _queries, _total, start, end, true, _token);
        }
    }

    internal static void Attention(CpuKernelDispatch kernels, JevHeads shape, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, Span<float> output, Span<float> scores, int queries, int total, int start, int end, bool packed, CancellationToken ct)
    {
        for (int head = start; head < end; head++)
        {
            int D = shape.Width, kv = head / (shape.Count / shape.KvCount);
            var query = q.Slice(head * queries * D, queries * D);
            var keys = k.Slice(kv * total * D, total * D);
            var values = v.Slice(kv * total * D, total * D);
            var target = output.Slice(head * queries * D, queries * D);
            if (packed) JevHeadAttention.Run(query, keys, values, target, scores, queries, total, ct, D, shape.Causal);
            else DenseHeadAttention.Run(kernels, query, keys, values, target, scores,
                1, queries, total, D, shape.Causal, 1 / MathF.Sqrt(D), ct, total - queries);
        }
    }
}
