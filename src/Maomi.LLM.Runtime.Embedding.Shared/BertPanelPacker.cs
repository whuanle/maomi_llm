using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// The two AVX2 loads of each 16-float weight row share one cache line.
// Allocate up to 60 bytes of padding per matrix within the panel budget.
internal sealed class AlignedPanels
{
    internal Memory<float> Values { get; }

    internal unsafe AlignedPanels(int length)
    {
        var storage = GC.AllocateUninitializedArray<float>(checked(length + 15), pinned: true);
        fixed (float* start = storage)
        {
            int offset = (int)((64 - ((nuint)start & 63)) & 63) / sizeof(float);
            Values = storage.AsMemory(offset, length);
        }
    }
}

// Only the first borrower packs a tensor. Hold both spans until all
// participating workers join, including on cancellation and failure.
internal sealed class BertPanelPacker(CpuScheduler scheduler, int threads)
    : SpareCpuWork(scheduler, threads)
{
    private nint _source, _target;
    private int _width, _panels, _next;
    private CancellationToken _token;

    internal static void Pack(BertPanelPacker? work, ReadOnlySpan<float> source, Span<float> target,
        int width, CancellationToken ct)
    {
        int workers = work?.AvailableWorkers ?? 1;
        if (workers <= 1 || width is not (384 or 512 or 1536 or 2048) ||
            source.Length < 128 * 1024 || source.Length % (16 * width) != 0 ||
            target.Length != source.Length || source.Overlaps(target))
        {
            PackedProjection.Pack(source, target, width, ct);
            return;
        }
        work!.Run(source, target, width, workers, ct);
    }

    private unsafe void Run(ReadOnlySpan<float> source, Span<float> target,
        int width, int workers, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* x = source, y = target)
        {
            _source = (nint)x;
            _target = (nint)y;
            _width = width;
            _panels = source.Length / (16 * width);
            _next = 0;
            _token = ct;
            try { RunWorkers(workers); }
            finally
            {
                _source = _target = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    protected override unsafe void Drain()
    {
        int size = _width * 16;
        while (!Failed)
        {
            int panel = Interlocked.Increment(ref _next) - 1;
            if (panel >= _panels) return;
            int offset = panel * size;
            PackedProjection.Pack(new ReadOnlySpan<float>((float*)_source + offset, size),
                new Span<float>((float*)_target + offset, size), _width, _token);
        }
    }
}
