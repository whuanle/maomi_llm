using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

// A single encoder step owns both dispatchers. Column ranges share only
// read-only input and weights. F16 decoding needs four private weight rows.
internal sealed class BertParallelProjection(CpuScheduler scheduler, CpuKernelDispatch cpu, int threads, BertEmbeddingDefinition definition,
    Func<IThreadPoolWorkItem, bool>? queue)
    : ParallelProjection(scheduler, threads)
{
    internal BertParallelProjection(CpuScheduler scheduler, CpuKernelDispatch cpu, int threads, BertEmbeddingDefinition definition)
        : this(scheduler, cpu, threads, definition, BertHelpers.Create(scheduler, cpu, threads)) { }

    internal BertPackedProjection Packed { get; } = new(scheduler, cpu, threads, queue);
    internal BertPackedAttention PackedAttention { get; } = new(scheduler, threads, queue);
    internal BertParallelActivation Activation { get; } = new(scheduler, cpu, threads, queue);
    internal JevHeadWork Attention { get; } = new(scheduler, cpu,
        new(definition.Heads, definition.Heads, definition.HiddenSize / definition.Heads, false), threads);

    internal bool TryProject(WeightEncoding encoding, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int rowBytes, CancellationToken ct)
    {
        if (rows < 8 || encoding is not (WeightEncoding.F32 or WeightEncoding.F16)) return false;
        int width = input.Length / rows;
        return width is 384 or 512 or 1536 or 2048 &&
            rowBytes == width * (encoding == WeightEncoding.F32 ? 4 : 2) &&
            TryRun(weights, input, output, rows, rowBytes, ct, minimumMacs: 1024 * 1024);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        int width = input.Length / rows, rowBytes = weights.Length / count;
        bool half = rowBytes == width * sizeof(ushort);
        Span<float> tile = stackalloc float[half ? 4 * width : 0];
        BertWorkspace.Project(cpu, weights, half ? WeightEncoding.F16 : WeightEncoding.F32,
            input, output, tile, rows, width, count, rowBytes, ct, stride);
    }
}
