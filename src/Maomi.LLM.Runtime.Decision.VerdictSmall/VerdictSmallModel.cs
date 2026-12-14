using System.Runtime.CompilerServices;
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
    internal float[] Forward(ClosedDecisionProfile profile, DecisionModelConstants constants, Span<byte> arena, int[] ids,
        Dictionary<string, IReadOnlyList<float>>? traces, CancellationToken ct)
    {
        const int H = 384, F = 1536;
        int n = ids.Length; if (n is < 1 or > 512) throw new EngineException(EngineError.InputLimitExceeded, "Encoder expects 1..512 tokens.", "tokens");
        var math = new CpuDecisionMath(_context, kernels, scheduler);
        int block = n * H;
        var scratch = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(arena);
        var x = scratch[..block];
        var norm = scratch.Slice(block, block);
        math.Embeddings(profile.Slot("embeddings.word_embeddings.weight"), ids, x, H, 250037, ct);
        // Single-sequence classifier: token type is zero at every position.
        Span<int> positions = stackalloc int[n];
        positions[0] = 0;
        math.Embeddings(profile.Slot("embeddings.token_type_embeddings.weight"), positions[..1], norm[..H], H, 2, ct);
        for (int row = 0; row < n; row++)
            CpuDecisionMath.Add(x.Slice(row * H, H), norm[..H], ct);
        for (int i = 0; i < n; i++) positions[i] = i;
        math.Embeddings(profile.Slot("embeddings.position_embeddings.weight"), positions, norm, H, 512, ct); CpuDecisionMath.Add(x, norm, ct);
        CpuDecisionMath.Norm(x, norm, constants.Vector(profile.Slot("embeddings.LayerNorm.weight")), constants.Vector(profile.Slot("embeddings.LayerNorm.bias")), n, H, 1e-12f, ct);
        // Swap the two live buffers after each normalization. Both slots stay
        // outside the projection and feed-forward scratch.
        var swap = x; x = norm; norm = swap;
        Capture(traces, "embedding", x);
        // Only x crosses sublayers. FF reuses the Q/K/V/attention blocks.
        // norm is also free during attention and after FF input projection.
        var q = scratch.Slice(2 * block, block);
        var k = scratch.Slice(3 * block, block);
        var v = scratch.Slice(4 * block, block);
        var attended = scratch.Slice(5 * block, block);
        var projected = q;
        var ff = scratch.Slice(2 * block, 4 * block);
        var scores = scratch.Slice(6 * block, n);
        Span<float> activated = stackalloc float[F];
        var layers = Layers.GetValue(profile, BindLayers);
        for (int layer = 0; layer < layers.Length; layer++)
        {
            ct.ThrowIfCancellationRequested();
            ref readonly var slots = ref layers[layer];
            math.Project(slots.Query.Weight, x, q, n, H, H, constants.Vector(slots.Query.Bias), ct);
            math.Project(slots.Key.Weight, x, k, n, H, H, constants.Vector(slots.Key.Bias), ct);
            math.Project(slots.Value.Weight, x, v, n, H, H, constants.Vector(slots.Value.Bias), ct);
            if (!VerdictAttention.TryRun(kernels, q, k, v, attended, norm, n, ct))
                CpuDecisionMath.Attention(q, H, k, H, v, H, attended, scores, n, 12, 32, default, default, false, ct, kernels);
            math.Project(slots.AttentionOutput.Weight, attended, projected, n, H, H, constants.Vector(slots.AttentionOutput.Bias), ct);
            CpuDecisionMath.Add(x, projected, ct);
            CpuDecisionMath.Norm(x, norm, constants.Vector(slots.AttentionNorm.Weight), constants.Vector(slots.AttentionNorm.Bias), n, H, 1e-12f, ct);
            swap = x; x = norm; norm = swap;
            math.Project(slots.Intermediate.Weight, x, ff, n, H, F, constants.Vector(slots.Intermediate.Bias), ct);
            for (int t = 0; t < n; t++)
            {
                var row = ff.Slice(t * F, F);
                TransformerKernels.GeluErf(row, activated, ct);
                activated.CopyTo(row);
            }
            math.Project(slots.Output.Weight, ff, norm, n, F, H, constants.Vector(slots.Output.Bias), ct);
            CpuDecisionMath.Add(x, norm, ct);
            CpuDecisionMath.Norm(x, norm, constants.Vector(slots.OutputNorm.Weight), constants.Vector(slots.OutputNorm.Bias), n, H, 1e-12f, ct);
            swap = x; x = norm; norm = swap;
            if (layer == 0) Capture(traces, "block0", x);
        }
        Capture(traces, "final", x); float[] vector = new float[H];
        for (int d = 0; d < H; d++) { double sum = 0; for (int t = 0; t < n; t++) sum += x[t * H + d]; vector[d] = (float)(sum / n); }
        Normalize(vector); Normalize(vector); ct.ThrowIfCancellationRequested(); return vector;
    }
    private static void Normalize(Span<float> vector)
    { double sum = 0; foreach (float x in vector) sum += (double)x * x; float denominator = (float)Math.Max(Math.Sqrt(sum), 1e-12); for (int i = 0; i < vector.Length; i++) vector[i] /= denominator; }
    private static void Capture(Dictionary<string, IReadOnlyList<float>>? traces, string name, ReadOnlySpan<float> values)
    { if (traces is not null) { traces.Add(name + "-first", Array.AsReadOnly(values[..384].ToArray())); traces.Add(name + "-last", Array.AsReadOnly(values[^384..].ToArray())); } }
}
