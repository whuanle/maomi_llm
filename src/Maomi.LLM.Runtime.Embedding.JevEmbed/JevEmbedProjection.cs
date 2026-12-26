using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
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

        // Four-column tails use the same FMA lane order. Keep the temporary
        // SiLU result under 16 KiB even at the maximum sequence length.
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
        if (rows == 1 && count % 8 == 0 && cpu.UsesFma && cpu.Mode == CpuKernelMode.Avx2 && Fma.IsSupported)
        {
            SingleRow(weights, input, output, width, count, ct);
            return;
        }
        if (JevPanel.TryProject(cpu, weights[..(4 * width)], input, output, rows, stride, ct))
        {
            for (int c = 4; c < count; c += 4)
                JevPanel.TryProject(cpu, weights.Slice(c * width, 4 * width), input, output[c..], rows, stride, ct);
            return;
        }
        EmbeddingProjection.Project(cpu, weights, input, output, rows, width, stride, 0, count, ct);
    }

    // The last Qwen3 projection has one live row. Eight independent dots
    // amortize each input load and hide the FMA accumulation latency.
    private static void SingleRow(ReadOnlySpan<float> weights, ReadOnlySpan<float> input, Span<float> output,
        int width, int count, CancellationToken ct)
    {
        ref float x = ref MemoryMarshal.GetReference(input);
        ref float w = ref MemoryMarshal.GetReference(weights);
        for (int col = 0; col < count; col += 8)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<float> a = default, b = default, c = default, d = default;
            Vector256<float> e = default, f = default, g = default, h = default;
            for (int i = 0; i < width; i += 8)
            {
                var v = Vector256.LoadUnsafe(ref x, (nuint)i);
                int k = col * width + i;
                a = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)k), a);
                b = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + width)), b);
                c = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 2 * width)), c);
                d = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 3 * width)), d);
                e = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 4 * width)), e);
                f = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 5 * width)), f);
                g = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 6 * width)), g);
                h = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref w, (nuint)(k + 7 * width)), h);
            }
            output[col] = Sum(a); output[col+1] = Sum(b);
            output[col+2] = Sum(c); output[col+3] = Sum(d);
            output[col+4] = Sum(e); output[col+5] = Sum(f);
            output[col+6] = Sum(g); output[col+7] = Sum(h);
        }
        static float Sum(Vector256<float> v)
        {
            float sum = 0;
            for (int i = 0; i < 8; i++) sum += v[i];
            return sum;
        }
    }
}
