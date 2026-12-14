using System.Runtime.CompilerServices;
using Maomi.LLM.Runtime.Execution;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal readonly ref struct WattFlashModel(InferenceContext context, CpuKernelDispatch kernels, CpuScheduler? scheduler)
{
    private readonly InferenceContext _context = context;
    // A profile owns its slot ordering. Keep no model, weight, or context reference in the table value.
    private static readonly ConditionalWeakTable<ClosedDecisionProfile, Layer[]> Layers = new();
    private readonly record struct Layer(int AttentionNorm, int Qkv, int AttentionOutput, int MlpNorm, int Wi, int Wo);
    private static Layer[] BindLayers(ClosedDecisionProfile profile)
    {
        var layers = new Layer[22];
        for (int i = 0; i < layers.Length; i++)
        {
            string prefix = $"backbone.model.layers.{i}.";
            int Bind(string name) => profile.Slot(prefix + name);
            layers[i] = new(i == 0 ? -1 : Bind("attn_norm.weight"), Bind("attn.Wqkv.weight"), Bind("attn.Wo.weight"),
                Bind("mlp_norm.weight"), Bind("mlp.Wi.weight"), Bind("mlp.Wo.weight"));
        }
        return layers;
    }
    internal float[][] Forward(ClosedDecisionProfile profile, DecisionModelConstants constants, Span<byte> arena, WattLayout layout,
        Dictionary<string, IReadOnlyList<float>>? traces, CancellationToken ct)
    {
        const int H = 384, F = 1152;
        int n = layout.Ids.Length; var math = new CpuDecisionMath(_context, kernels, scheduler);
        int block = n * H;
        var scratch = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(arena);
        var x = scratch[..block];
        var norm = scratch.Slice(block, block);
        math.Embeddings(profile.Slot("backbone.model.embeddings.tok_embeddings.weight"), layout.Ids, x, H, 256000, ct);
        CpuDecisionMath.Norm(x, norm, constants.Vector(profile.Slot("backbone.model.embeddings.norm.weight")), default, n, H, 1e-5f, ct); norm.CopyTo(x);
        Capture(traces, "embedding", x);
        // QKV, rotated heads and attention output are dead before the MLP.
        // Only x survives Wi. Its normalized input can hold the output projection.
        var qkv = scratch.Slice(2 * block, 3 * block);
        var q = scratch.Slice(5 * block, block);
        var k = scratch.Slice(6 * block, block);
        var attended = scratch.Slice(7 * block, block);
        var projected = qkv[..block];
        var wi = scratch.Slice(2 * block, 6 * block);
        var act = wi[..(3 * block)];
        var scores = scratch.Slice(8 * block, n);
        Span<float> activated = stackalloc float[F];
        var layers = Layers.GetValue(profile, BindLayers);
        for (int layer = 0; layer < layers.Length; layer++)
        {
            ct.ThrowIfCancellationRequested();
            ref readonly var slots = ref layers[layer];
            if (layer != 0) CpuDecisionMath.Norm(x, norm, constants.Vector(slots.AttentionNorm), default, n, H, 1e-5f, ct);
            math.Project(slots.Qkv, norm, qkv, n, H, 3 * H, default, ct);
            Rotate(qkv, q, k, layout.Positions, constants.Cos, constants.Sin, ct);
            // QKV has consumed the normalized input. The next Norm overwrites this scratch.
            if (!WattAttention.TryRun(kernels, q, k, qkv[(2 * H)..], attended, norm,
                layout.Positions, layout.Segments, layer % 3 != 0, ct))
                CpuDecisionMath.Attention(q, H, k, H, qkv[(2 * H)..], 3 * H, attended, scores, n, 6, 64,
                    layout.Positions, layout.Segments, layer % 3 != 0, ct, kernels);
            math.Project(slots.AttentionOutput, attended, projected, n, H, H, default, ct); CpuDecisionMath.Add(x, projected, ct);
            CpuDecisionMath.Norm(x, norm, constants.Vector(slots.MlpNorm), default, n, H, 1e-5f, ct);
            math.Project(slots.Wi, norm, wi, n, H, 2 * F, default, ct);
            for (int t = 0; t < n; t++)
            {
                // Compact left to right. Row t only overwrites previously consumed
                // data, including the first half of row zero after GELU.
                TransformerKernels.GeluErf(wi.Slice(t * 2 * F, F), activated, ct);
                var gate = wi.Slice(t * 2 * F + F, F);
                var target = act.Slice(t * F, F);
                if (kernels.Mode == CpuKernelMode.Avx2 && Vector256.IsHardwareAccelerated)
                {
                    for (int i = 0; i < F; i += 8)
                        (Vector256.Create(activated.Slice(i, 8)) * Vector256.Create(gate.Slice(i, 8))).CopyTo(target[i..]);
                }
                else for (int i = 0; i < F; i++) target[i] = activated[i] * gate[i];
            }
            CpuDecisionMath.Finite(act, ct);
            math.Project(slots.Wo, act, norm, n, F, H, default, ct); CpuDecisionMath.Add(x, norm, ct);
            if (layer == 0) Capture(traces, "block0", x);
        }
        CpuDecisionMath.Norm(x, norm, constants.Vector(profile.Slot("backbone.model.final_norm.weight")), default, n, H, 1e-5f, ct); Capture(traces, "final", norm);
        float[][] logits = new float[layout.Markers.Length][];
        var headActivation = q[..H]; var headNorm = k[..H]; Span<float> scalar = stackalloc float[1];
        for (int qi = 0; qi < logits.Length; qi++)
        {
            logits[qi] = new float[layout.Markers[qi].Length];
            for (int i = 0; i < logits[qi].Length; i++)
            {
                ct.ThrowIfCancellationRequested();
                math.Project(profile.Slot("scorer.0.weight"), norm.Slice(layout.Markers[qi][i] * H, H), projected[..H], 1, H, H, constants.Vector(profile.Slot("scorer.0.bias")), ct);
                TransformerKernels.GeluErf(projected[..H], headActivation, ct);
                CpuDecisionMath.Norm(headActivation, headNorm, constants.Vector(profile.Slot("scorer.2.weight")), constants.Vector(profile.Slot("scorer.2.bias")), 1, H, 1e-5f, ct);
                math.Project(profile.Slot("scorer.4.weight"), headNorm, scalar, 1, H, 1, constants.Vector(profile.Slot("scorer.4.bias")), ct);
                logits[qi][i] = scalar[0];
            }
        }
        ct.ThrowIfCancellationRequested(); return logits;
    }
    private void Rotate(ReadOnlySpan<float> packed, Span<float> q, Span<float> k, int[] positions, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin, CancellationToken ct)
    {
        for (int t = 0; t < positions.Length; t++) for (int h = 0; h < 6; h++)
        {
            ct.ThrowIfCancellationRequested(); int raw = t * 1152 + h * 64, dest = t * 384 + h * 64, angle = positions[t] * 32;
            if (kernels.Mode == CpuKernelMode.Avx2 && Vector256.IsHardwareAccelerated)
            {
                for (int d = 0; d < 32; d += 8)
                {
                    var c = Vector256.Create(cos.Slice(angle + d, 8));
                    var s = Vector256.Create(sin.Slice(angle + d, 8));
                    var q0 = Vector256.Create(packed.Slice(raw + d, 8));
                    var q1 = Vector256.Create(packed.Slice(raw + d + 32, 8));
                    var k0 = Vector256.Create(packed.Slice(raw + 384 + d, 8));
                    var k1 = Vector256.Create(packed.Slice(raw + 384 + d + 32, 8));
                    (q0 * c - q1 * s).CopyTo(q[(dest + d)..]);
                    (q1 * c + q0 * s).CopyTo(q[(dest + d + 32)..]);
                    (k0 * c - k1 * s).CopyTo(k[(dest + d)..]);
                    (k1 * c + k0 * s).CopyTo(k[(dest + d + 32)..]);
                }
                continue;
            }
            for (int d = 0; d < 32; d++)
            {
                float c = cos[angle + d], s = sin[angle + d];
                q[dest + d] = packed[raw + d] * c - packed[raw + d + 32] * s;
                q[dest + d + 32] = packed[raw + d + 32] * c + packed[raw + d] * s;
                k[dest + d] = packed[raw + 384 + d] * c - packed[raw + 384 + d + 32] * s;
                k[dest + d + 32] = packed[raw + 384 + d + 32] * c + packed[raw + 384 + d] * s;
            }
        }
    }
    private static void Capture(Dictionary<string, IReadOnlyList<float>>? traces, string name, ReadOnlySpan<float> values)
    { if (traces is not null) { traces.Add(name + "-first", Array.AsReadOnly(values[..384].ToArray())); traces.Add(name + "-last", Array.AsReadOnly(values[^384..].ToArray())); } }
}
