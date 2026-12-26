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
    internal const int WideMinRows = 128;
    private bool _fold, _wide;

    internal void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, bool fold, CancellationToken ct, bool finalCausal = false)
    {
        if (rows is < 1 or > JevEmbedSpec.MaxTokens || width is not (896 or 1024 or 2048 or 3072 or 4864) ||
            columns < 16 || columns % 16 != 0 || input.Length != rows * width || output.Length != (long)rows * columns ||
            weights.Length != (long)width * columns * sizeof(float) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid JevEmbed projection.");
        _fold = fold;
        // Keep Qwen3 Q/K/V in their original lane order. The longer sequential
        // FMA chain here exceeded the frozen 1024-token hidden-state tolerance.
        _wide = !fold && !finalCausal && rows >= WideMinRows && cpu.UsesFp32Fma &&
            (width >= 2048 || (width == JevEmbedSpec.Qwen3.Hidden && columns == JevEmbedSpec.Qwen3.Intermediate));
        if (cpu.Mode != CpuKernelMode.Avx2 || !TryRun(weights, input, output, rows, width * sizeof(float), ct))
            ProjectColumns(weights, input, output, rows, columns, columns, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> bytes, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        int width = input.Length / rows;
        var weights = MemoryMarshal.Cast<byte, float>(bytes);
        if (_wide)
        {
            JevWideProjection.Project(weights, input, output, rows, width, stride, count, ct);
            return;
        }
        if (!_fold)
        {
            // Reuse up to 192 rows of a long Q/K/V or KaLM output projection
            // across all columns in this partition. Keep triples intact and
            // include a single trailing row in the last block.
            if (rows >= 512 && width <= 1024 && cpu.UsesFp32Fma)
            {
                const int block = 192;
                for (int start = 0; start < rows;)
                {
                    int left = rows - start;
                    int n = left == block + 1 ? left : Math.Min(block, left);
                    Columns(weights, input.Slice(start * width, n * width), output[(start * stride)..],
                        n, width, stride, count, ct);
                    start += n;
                }
                return;
            }
            Columns(weights, input, output, rows, width, stride, count, ct);
            return;
        }

        // Limit the temporary up projection to 32 KiB on the SIMD path.
        bool fast = cpu.UsesFp32Fma && count % 8 == 0;
        int chunk = rows <= 256 && count % 16 == 0 ? 16 : fast ? 8 : 4;
        Span<float> up = stackalloc float[rows * chunk];
        for (int c = 0; c < count; c += chunk)
        {
            Columns(weights.Slice(c * width, chunk * width), input, up, rows, width, chunk, chunk, ct);
            for (int r = 0; r < rows; r++)
            {
                var gate = output.Slice(r * stride + c, chunk);
                if (!fast)
                {
                    JevEmbedMath.GatedSilu(gate, up.Slice(r * chunk, chunk), gate, ct);
                    continue;
                }
                for (int i = 0; i < chunk; i += 8)
                {
                    var x = Vector256.Create<float>(gate[i..]);
                    var exp = BertFloatMath.ExpNegative(-Vector256.Abs(x));
                    var numerator = Avx.BlendVariable(Vector256<float>.One, exp, x);
                    var silu = x * (numerator / (Vector256<float>.One + exp));
                    (silu * Vector256.Create<float>(up[(r * chunk + i)..])).CopyTo(gate[i..]);
                }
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
