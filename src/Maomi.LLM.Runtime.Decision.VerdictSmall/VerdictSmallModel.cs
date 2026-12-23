using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

internal readonly ref struct VerdictSmallModel(InferenceContext context, CpuKernelDispatch kernels, CpuScheduler? scheduler)
{
    private readonly InferenceContext _context = context;
    // Bind by validated profile, never by a presumed tensor ordering. Only slot numbers survive binding.
    private static readonly ConditionalWeakTable<ClosedDecisionProfile, Layer[]> Layers = new();
    private readonly record struct Weights(int Weight, int Bias);
    private readonly record struct Layer(Weights Query, Weights Key, Weights Value, Weights AttentionOutput,
        Weights AttentionNorm, Weights Intermediate, Weights Output, Weights OutputNorm);
    private static Layer[] BindLayers(ClosedDecisionProfile profile)
    {
        var layers = new Layer[12];
        for (int i = 0; i < layers.Length; i++)
        {
            string prefix = $"encoder.layer.{i}.";
            Weights Bind(string name) => new(profile.Slot(prefix + name + ".weight"), profile.Slot(prefix + name + ".bias"));
            layers[i] = new(Bind("attention.self.query"), Bind("attention.self.key"), Bind("attention.self.value"),
                Bind("attention.output.dense"), Bind("attention.output.LayerNorm"), Bind("intermediate.dense"),
                Bind("output.dense"), Bind("output.LayerNorm"));
        }
        return layers;
    }
    internal void Forward(ClosedDecisionProfile profile, DecisionModelConstants constants, Span<byte> arena,
        int n, ReadOnlySpan<int[]> sequences, Span<float[]> vectors,
        Dictionary<string, IReadOnlyList<float>>? traces, CancellationToken ct)
    {
        using var placement = new PerformanceCoreScope();
        const int H = 384, F = 1536;
        int traceLength = sequences[0].Length * H;
        var math = new CpuDecisionMath(_context, kernels);
        var projection = new VerdictProjection(_context, kernels, scheduler, constants);
        var attention = kernels.Mode == CpuKernelMode.Avx2 && scheduler is { MaxConcurrency: > 1 } &&
            (sequences.Length > 1 || n >= 32) ? new VerdictAttentionWorkers(scheduler, kernels) : null;
        var normalization = kernels.Mode == CpuKernelMode.Avx2 && scheduler is { MaxConcurrency: > 1 } && n >= 96
            ? new VerdictNormalizationWorkers(scheduler, kernels.UsesFp32Fma) : null;
        int block = n * H;
        var scratch = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(arena);
        // The score row moves to the stack so its arena space can align all six blocks.
        if (n >= 8)
        {
            unsafe
            {
                fixed (byte* start = arena)
                    scratch = scratch[((int)(-(nint)start & 31) / sizeof(float))..];
            }
        }
        var x = scratch[..block];
        var norm = scratch.Slice(block, block);
        int words = profile.Slot("embeddings.word_embeddings.weight");
        Span<int> positions = stackalloc int[n];
        int offset = 0;
        foreach (int[] ids in sequences)
        {
            math.Embeddings(words, ids, x.Slice(offset * H, ids.Length * H), H, 250037, ct);
            for (int i = 0; i < ids.Length; i++) positions[offset + i] = i;
            offset += ids.Length;
        }
        // Every sequence starts at position zero and has token type zero.
        math.Embeddings(profile.Slot("embeddings.token_type_embeddings.weight"), positions[..1], norm[..H], H, 2, ct);
        for (int row = 0; row < n; row++)
            CpuDecisionMath.Add(x.Slice(row * H, H), norm[..H], ct);
        math.Embeddings(profile.Slot("embeddings.position_embeddings.weight"), positions, norm, H, 512, ct);
        AddAndNormalize(normalization, x, norm, norm, constants.Vector(profile.Slot("embeddings.LayerNorm.weight")),
            constants.Vector(profile.Slot("embeddings.LayerNorm.bias")), ct);
        // Swap the two live buffers after each normalization. Both slots stay
        // outside the projection and feed-forward scratch.
        var swap = x; x = norm; norm = swap;
        Capture(traces, "embedding", x[..traceLength]);
        // Only x crosses sublayers. FF reuses the Q/K/V/attention blocks.
        // norm is also free during attention and after FF input projection.
        var q = scratch.Slice(2 * block, block);
        var k = scratch.Slice(3 * block, block);
        var v = scratch.Slice(4 * block, block);
        var attended = scratch.Slice(5 * block, block);
        var projected = q;
        var ff = scratch.Slice(2 * block, 4 * block);
        Span<float> scores = stackalloc float[n];
        var layers = Layers.GetValue(profile, BindLayers);
        for (int layer = 0; layer < layers.Length; layer++)
        {
            ct.ThrowIfCancellationRequested();
            ref readonly var slots = ref layers[layer];
            projection.Project(slots.Query.Weight, x, q, n, H, H, constants.Vector(slots.Query.Bias), ct);
            projection.Project(slots.Key.Weight, x, k, n, H, H, constants.Vector(slots.Key.Bias), ct);
            projection.Project(slots.Value.Weight, x, v, n, H, H, constants.Vector(slots.Value.Bias), ct);
            if (attention?.TryRun(scratch.Slice(2 * block, 4 * block), norm, sequences, ct) != true)
            {
                offset = 0;
                foreach (int[] ids in sequences)
                {
                    int length = ids.Length * H;
                    var queries = q.Slice(offset, length);
                    var keys = k.Slice(offset, length);
                    var values = v.Slice(offset, length);
                    var destination = attended.Slice(offset, length);
                    if (!VerdictAttention.TryRun(kernels, queries, keys, values, destination, norm, ids.Length, ct))
                        CpuDecisionMath.Attention(queries, H, keys, H, values, H, destination, scores[..ids.Length],
                            ids.Length, 12, 32, default, default, false, ct, kernels);
                    offset += length;
                }
            }
            projection.Project(slots.AttentionOutput.Weight, attended, projected, n, H, H, constants.Vector(slots.AttentionOutput.Bias), ct);
            AddAndNormalize(normalization, x, projected, norm, constants.Vector(slots.AttentionNorm.Weight), constants.Vector(slots.AttentionNorm.Bias), ct);
            swap = x; x = norm; norm = swap;
            projection.Project(slots.Intermediate.Weight, x, ff, n, H, F, constants.Vector(slots.Intermediate.Bias), ct, activate: true);
            projection.Project(slots.Output.Weight, ff, norm, n, F, H, constants.Vector(slots.Output.Bias), ct);
            AddAndNormalize(normalization, x, norm, norm, constants.Vector(slots.OutputNorm.Weight), constants.Vector(slots.OutputNorm.Bias), ct);
            swap = x; x = norm; norm = swap;
            if (layer == 0) Capture(traces, "block0", x[..traceLength]);
        }
        Capture(traces, "final", x[..traceLength]);
        offset = 0;
        for (int i = 0; i < sequences.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            int count = sequences[i].Length;
            float[] vector = new float[H];
            for (int d = 0; d < H; d++)
            {
                double sum = 0;
                for (int t = 0; t < count; t++) sum += x[offset + t * H + d];
                vector[d] = (float)(sum / count);
            }
            Normalize(vector);
            Normalize(vector);
            vectors[i] = vector;
            offset += count * H;
        }
        ct.ThrowIfCancellationRequested();
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AddAndNormalize(VerdictNormalizationWorkers? workers, Span<float> input, ReadOnlySpan<float> residual, Span<float> output,
        ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, CancellationToken ct)
    {
        const int width = 384;
        if (kernels.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported)
        {
            CpuDecisionMath.Add(input, residual, ct);
            CpuDecisionMath.Norm(input, output, weight, bias, input.Length / width, width, 1e-12f, ct);
            return;
        }

        if (workers?.TryRun(input, residual, output, weight, bias, ct) != true)
            NormalizeRows(input, residual, output, weight, bias, ct, kernels.UsesFp32Fma);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void NormalizeRows(Span<float> input, ReadOnlySpan<float> residual, Span<float> output,
        ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, CancellationToken ct, bool fp32)
    {
        if (fp32)
        {
            NormalizeFloat(input, residual, output, weight, bias, ct);
            return;
        }
        const int width = 384;
        // Interleave four independent rows. Preserve the order of the FP64 reductions
        // and finish reading each residual before its storage is reused for output.
        int rows = input.Length / width;
        Span<double> means = stackalloc double[4];
        Span<double> scales = stackalloc double[4];
        for (int start = 0; start < rows; start += 4)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(4, rows - start);
            var group = input.Slice(start * width, count * width);
            var add = residual.Slice(start * width, count * width);
            for (int i = 0; i < group.Length; i += 8)
                (Vector256.Create(group.Slice(i, 8)) + Vector256.Create(add.Slice(i, 8))).CopyTo(group[i..]);

            var a = group[..width];
            var b = group.Slice(Math.Min(1, count - 1) * width, width);
            var c = group.Slice(Math.Min(2, count - 1) * width, width);
            var d = group.Slice((count - 1) * width, width);
            double sa = 0, sb = 0, sc = 0, sd = 0;
            for (int i = 0; i < width; i++)
            {
                sa += a[i]; sb += b[i]; sc += c[i]; sd += d[i];
            }
            sa /= width; sb /= width; sc /= width; sd /= width;
            means[0] = sa; means[1] = sb; means[2] = sc; means[3] = sd;
            double va = 0, vb = 0, vc = 0, vd = 0;
            for (int i = 0; i < width; i++)
            {
                double da = a[i] - sa, db = b[i] - sb, dc = c[i] - sc, dd = d[i] - sd;
                va += da * da; vb += db * db; vc += dc * dc; vd += dd * dd;
            }
            if (!double.IsFinite(va) || !double.IsFinite(vb) || !double.IsFinite(vc) || !double.IsFinite(vd))
                throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
            scales[0] = Math.Sqrt(va / width + 1e-12f);
            scales[1] = Math.Sqrt(vb / width + 1e-12f);
            scales[2] = Math.Sqrt(vc / width + 1e-12f);
            scales[3] = Math.Sqrt(vd / width + 1e-12f);
            for (int lane = 0; lane < count; lane++)
            {
                var row = group.Slice(lane * width, width);
                var dest = output.Slice((start + lane) * width, width);
                var mean = Vector256.Create(means[lane]);
                var denominator = Vector256.Create(scales[lane]);
                for (int i = 0; i < width; i += 4)
                {
                    var x = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(i, 4)));
                    var scale = Avx.ConvertToVector256Double(Vector128.Create(weight.Slice(i, 4)));
                    var shift = Avx.ConvertToVector256Double(Vector128.Create(bias.Slice(i, 4)));
                    var result = Avx.ConvertToVector128Single((x - mean) / denominator * scale + shift);
                    if (!Vector128.LessThanAll(Vector128.Abs(result), Vector128.Create(float.PositiveInfinity)))
                        throw new ArithmeticException("Kernel result exceeds finite F32 range.");
                    result.CopyTo(dest[i..]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NormalizeFloat(Span<float> input, ReadOnlySpan<float> residual, Span<float> output,
        ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, CancellationToken ct)
    {
        const int width = 384;
        for (int start = 0; start < input.Length; start += width)
        {
            ct.ThrowIfCancellationRequested();
            // Read the entire residual before reusing it as the destination.
            var row = input.Slice(start, width);
            var sum = Vector256<float>.Zero;
            for (int i = 0; i < width; i += 8)
            {
                var value = Vector256.Create(row[i..]) + Vector256.Create(residual[(start + i)..]);
                value.CopyTo(row[i..]);
                sum += value;
            }
            var mean = Vector256.Create(Vector256.Sum(sum) / width);
            var variance = Vector256<float>.Zero;
            for (int i = 0; i < width; i += 8)
            {
                var centered = Vector256.Create(row[i..]) - mean;
                variance = Fma.MultiplyAdd(centered, centered, variance);
            }
            float divisor = MathF.Sqrt(Vector256.Sum(variance) / width + 1e-12f);
            if (!float.IsFinite(divisor))
            {
                CpuDecisionMath.Norm(row, output.Slice(start, width), weight, bias, 1, width, 1e-12f, ct);
                continue;
            }
            var inverse = Vector256.Create(1f / divisor);
            for (int i = 0; i < width; i += 8)
            {
                var normalized = (Vector256.Create(row[i..]) - mean) * inverse;
                var result = Fma.MultiplyAdd(normalized, Vector256.Create(weight[i..]), Vector256.Create(bias[i..]));
                if (!Vector256.LessThanAll(Vector256.Abs(result), Vector256.Create(float.PositiveInfinity)))
                    throw new ArithmeticException("Kernel result exceeds finite F32 range.");
                result.CopyTo(output[(start + i)..]);
            }
        }
    }

    private static void Normalize(Span<float> vector)
    { double sum = 0; foreach (float x in vector) sum += (double)x * x; float denominator = (float)Math.Max(Math.Sqrt(sum), 1e-12); for (int i = 0; i < vector.Length; i++) vector[i] /= denominator; }
    private static void Capture(Dictionary<string, IReadOnlyList<float>>? traces, string name, ReadOnlySpan<float> values)
    { if (traces is not null) { traces.Add(name + "-first", Array.AsReadOnly(values[..384].ToArray())); traces.Add(name + "-last", Array.AsReadOnly(values[^384..].ToArray())); } }
}
