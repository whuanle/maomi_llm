using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// The session owns this dispatcher. The gate and up matrices have identical
// column layouts, so an up worker can finish its own part of the gated SiLU.
internal sealed class JevEmbedProjection(CpuScheduler scheduler, CpuKernelDispatch cpu)
    : ParallelProjection(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private bool _fold;

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, bool fold, CancellationToken ct)
    {
        if (rows is < 1 or > JevEmbedSpec.MaxTokens || width is not (896 or 1024 or 2048 or 3072 or 4864) ||
            columns < 16 || columns % 16 != 0 || input.Length != rows * width || output.Length != (long)rows * columns ||
            weights.Length != (long)width * columns * sizeof(float) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid JevEmbed projection.");
        _fold = fold;
        if (cpu.Mode != CpuKernelMode.Avx2 || !TryRun(weights, input, output, rows, width * sizeof(float), ct))
            ProjectColumns(weights, input, output, rows, columns, columns, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> bytes, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        int width = input.Length / rows;
        var weights = MemoryMarshal.Cast<byte, float>(bytes);
        if (!_fold)
        {
            Columns(weights, input, output, rows, width, stride, count, ct);
            return;
        }

        // Use one cache line per row for short inputs, at most 16 KiB per worker.
        int chunk = rows <= 256 && count % 16 == 0 ? 16 : 4;
        Span<float> up = stackalloc float[rows * chunk];
        for (int c = 0; c < count; c += chunk)
        {
            Columns(weights.Slice(c * width, chunk * width), input, up, rows, width, chunk, chunk, ct);
            for (int r = 0; r < rows; r++)
            {
                var gate = output.Slice(r * stride + c, chunk);
                JevEmbedMath.GatedSilu(gate, up.Slice(r * chunk, chunk), gate, ct);
            }
        }
    }

    private void Columns(ReadOnlySpan<float> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int stride, int count, CancellationToken ct)
    {
        if (JevPanel.TryProject(cpu, weights[..(4 * width)], input, output, rows, stride, ct))
        {
            for (int c = 4; c < count; c += 4)
                JevPanel.TryProject(cpu, weights.Slice(c * width, 4 * width), input, output[c..], rows, stride, ct);
            return;
        }
        EmbeddingProjection.Project(cpu, weights, input, output, rows, width, stride, 0, count, ct);
    }
}
