using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal sealed class MiniLmParallelProjection(CpuScheduler scheduler, CpuKernelDispatch cpu,
    Func<IThreadPoolWorkItem, bool>? queue, bool packed = false)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    internal MiniLmParallelProjection(CpuScheduler scheduler, CpuKernelDispatch cpu)
        : this(scheduler, cpu, BertHelpers.Create(scheduler, cpu, Math.Min(4, scheduler.MaxConcurrency))) { }

    internal BertPackedProjection Packed { get; } = new(scheduler, cpu, Math.Min(4, scheduler.MaxConcurrency), queue);
    internal BertPackedAttention PackedAttention { get; } = new(scheduler, Math.Min(4, scheduler.MaxConcurrency), queue, shortJoin: packed);
    internal BertParallelActivation Activation { get; } = new(scheduler, cpu, Math.Min(4, scheduler.MaxConcurrency), queue, shortJoin: packed);
    internal JevHeadWork Attention { get; } = new(scheduler, cpu, new(12, 12, 32, false));
    private WeightEncoding _encoding;

    internal bool TryProject(WeightEncoding encoding, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int rowBytes, CancellationToken ct)
    {
        if (rows < 1 || input.Length / rows is not (384 or 1536) ||
            encoding is not (WeightEncoding.F32 or WeightEncoding.F16 or WeightEncoding.Q8_0)) return false;
        _encoding = encoding;
        return TryRun(weights, input, output, rows, rowBytes, ct, minimumMacs: 1024 * 1024);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int stride, int count, CancellationToken ct)
    {
        if (_encoding == WeightEncoding.F32)
        {
            EmbeddingProjection.Project(cpu, MemoryMarshal.Cast<byte, float>(weights), input, output, rows,
                input.Length / rows, stride, 0, count, ct, encoder: true);
            return;
        }

        // Four local rows per worker. Never share the caller's decode buffer.
        int width = input.Length / rows;
        Span<float> panel = stackalloc float[4 * width];
        int bytes = weights.Length / count * 4;
        for (int col = 0; col < count; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            var src = weights.Slice(col / 4 * bytes, bytes);
            if (_encoding == WeightEncoding.Q8_0) MiniLmQ8.DecodePanel(src, panel);
            else BertWorkspace.ExpandHalf(MemoryMarshal.Cast<byte, ushort>(src), panel, true);
            EmbeddingProjection.Project(cpu, panel, input, output, rows, width, stride, col, 4, ct, encoder: true);
        }
    }
}
