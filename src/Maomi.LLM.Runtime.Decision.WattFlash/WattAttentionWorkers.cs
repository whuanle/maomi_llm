using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

// After rotation the packed Q and K are dead. Move V into the old normalization
// block and give each worker a disjoint slice of the packed QKV scratch.
internal sealed class WattAttentionWorkers(CpuScheduler scheduler, CpuKernelDispatch cpu)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private const int Hidden = 384;
    private int[]? _segments;
    private int _state;
    private nint _arena;
    private int _next, _partitions;
    private bool _local, _lastLayer;
    private CancellationToken _token;

    internal unsafe bool TryRun(Span<float> scratch, WattLayout layout, bool local, CancellationToken ct, bool lastLayer)
    {
        int degree = AvailableWorkers;
        if (degree < 2) return false;
        // WattLayout builds the state first, then monotonically numbered questions.
        int n = layout.Ids.Length;
        int state = Array.FindIndex(layout.Segments, segment => segment != 0);
        if (state <= 0 || layout.Segments.Length != n || n is < 16 or > 8192) return false;
        int block = n * Hidden;
        var arena = scratch.Slice(block, 7 * block);
        for (int i = 0; i < n; i++)
        {
            if ((i & 63) == 0) ct.ThrowIfCancellationRequested();
            arena.Slice(block + (3 * i + 2) * Hidden, Hidden).CopyTo(arena[(i * Hidden)..]);
        }
        Enter();
        fixed (float* start = arena)
        {
            _arena = (nint)start;
            _segments = layout.Segments;
            _state = state;
            _token = ct;
            _local = local;
            _lastLayer = lastLayer;
            // Each long-input worker owns one full head and half of a
            // second head. A quarter of QKV gives 288 scratch floats per
            // token, above the 210 needed for one packed attention head.
            _partitions = degree == 4 && n >= 128 ? 4 : 3;
            _next = 0;
            try { RunWorkers(Math.Min(degree, _partitions)); }
            finally
            {
                _arena = 0;
                _segments = null;
                _token = default;
                Exit();
            }
        }
        WattAttention.CheckOutput(arena[(6 * block)..], state, lastLayer, ct);
        return true;
    }

    protected override unsafe void Drain()
    {
        using var placement = new PerformanceCoreScope();
        // RunWorkers joins all borrowers before the pinned scope is released.
        var segments = _segments!;
        int block = segments.Length * Hidden;
        var arena = new Span<float>((void*)_arena, 7 * block);
        var q = arena.Slice(4 * block, block);
        var k = arena.Slice(5 * block, block);
        var v = arena[..block];
        var output = arena[(6 * block)..];
        int size = 3 * block / _partitions;
        while (!Failed)
        {
            int part = Interlocked.Increment(ref _next) - 1;
            if (part >= _partitions) return;
            var work = arena.Slice(block + part * size, size);
            if (_partitions == 3)
            {
                WattAttention.RunHeads(cpu, q, k, v, Hidden, output, work,
                    segments, _state, 2 * part, 2, _local, _token, lastLayer: _lastLayer);
                continue;
            }

            WattAttention.RunHeads(cpu, q, k, v, Hidden, output, work,
                segments, _state, part, 1, _local, _token, lastLayer: _lastLayer);
            WattAttention.RunHeads(cpu, q, k, v, Hidden, output, work,
                segments, _state, 4 + part / 2, 1, _local, _token, queryHalf: part % 2, lastLayer: _lastLayer);
        }
    }
}
