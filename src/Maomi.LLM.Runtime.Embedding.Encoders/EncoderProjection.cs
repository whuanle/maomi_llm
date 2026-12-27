using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// Synchronous dispatch under the calling operation's CPU permit. Disjoint
// destination columns are joined before releasing the mapped tensor lease.
internal sealed class EncoderProjection(CpuScheduler scheduler, CpuKernelDispatch cpu,
    Func<IThreadPoolWorkItem, bool>? queue)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency), queue)
{
    internal EncoderProjection(CpuScheduler scheduler, CpuKernelDispatch cpu)
        : this(scheduler, cpu, BertHelpers.Create(scheduler, cpu, Math.Min(4, scheduler.MaxConcurrency))) { }

    internal BertPackedAttention FullAttention { get; } = new(scheduler, Math.Min(4, scheduler.MaxConcurrency), queue);
    internal EncoderAttention Attention { get; } = new(scheduler, cpu, queue);
    private readonly CpuScheduler _scheduler = scheduler;
    private BertPanelPacker? _packer;
    internal BertPanelPacker Packer => _packer ??= new(_scheduler, Math.Min(4, _scheduler.MaxConcurrency));
    internal BertParallelActivation Activation { get; } = new(scheduler, cpu, Math.Min(4, scheduler.MaxConcurrency), queue);
    private bool _packed, _bfloat;

    internal bool TryBFloat16(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || width is not (384 or 1536)) return false;
        _bfloat = true;
        try { return TryRun(weights, input, output, rows, width * sizeof(ushort), ct, minimumMacs: 1024 * 1024); }
        finally { _bfloat = false; }
    }

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, CancellationToken ct, bool packed = false)
    {
        _packed = packed;
        if (cpu.Mode != CpuKernelMode.Avx2 ||
            !TryRun(weights, input, output, rows, width * sizeof(float), ct, minimumMacs: 1024 * 1024))
            ProjectColumns(weights, input, output, rows, columns, columns, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        if (_bfloat)
        {
            // Each spare worker expands a private four-row tile, at most
            // 24 KiB. Strides remain relative to the full destination.
            int width = input.Length / rows;
            Span<float> tile = stackalloc float[EncoderBuffers.BFloatPanel * width];
            for (int col = 0; col < count; col += EncoderBuffers.BFloatPanel)
            {
                CpuWeightTiles.DecodeBFloat16(cpu, weights.Slice(2 * col * width, tile.Length * 2), tile, ct);
                EmbeddingProjection.Project(cpu, tile, input, output, rows, width, stride, col,
                    EncoderBuffers.BFloatPanel, ct, encoder: true);
            }
            return;
        }
        var matrix = MemoryMarshal.Cast<byte, float>(weights);
        if (_packed)
            PackedProjection.Project(matrix, input, output, rows, input.Length / rows, stride, ct, cpu);
        else
            EmbeddingProjection.Project(cpu, matrix, input, output, rows,
                input.Length / rows, stride, 0, count, ct, encoder: true);
    }
}
