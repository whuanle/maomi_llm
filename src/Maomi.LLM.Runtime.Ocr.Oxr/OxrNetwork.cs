using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

// Pinned SigLIP2-NaViT + soft visual tokenizer + Qwen3. All arithmetic is FP32;
// BF16 is a source storage format only. The workspace is borrowed synchronously.
internal static class OxrNetwork
{
    private const string VisionRoot = "visual_tokenizer.vit.vision_model.";
    internal static (int Height, int Width) Vision(InferenceContext context, OxrProjection kernels,
        OxrConstants constants, OxrRequest request, Span<float> fused, OxrObserver? observer,
        ref OxrArena arena, CancellationToken ct)
    {
        int start = arena.Mark;
        (int height, int width) = OxrImageProcessing.ResizeShape(request.Height, request.Width, request.MinPixels, request.MaxPixels);
        int gh = height / 16, gw = width / 16, count = checked(gh * gw), atoms = count / 4;
        if (fused.Length != atoms * 1024) throw new ArgumentException("OXR visual output shape.", nameof(fused));
        Span<float> hidden = arena.Floats(count * 1152), restored = arena.Floats(count * 1152);
        Span<int> order = arena.Ints(atoms); OxrImageProcessing.WindowOrder(gh, gw, order);
        Span<float> cosine = arena.Floats(count * 36), sine = arena.Floats(count * 36);
        int temporaries = arena.Mark;
        Span<float> patches = arena.Floats(count * 768);
        Span<int> pixelScratch = arena.Ints(checked(width * 3 + 2 * request.Width + 16));
        OxrImageProcessing.Patches(request.Image, height, width, patches, pixelScratch, ct, observer);
        observer?.Patches(patches, gh, gw);
        OxrMath.Affine(context, kernels, constants, VisionRoot + "embeddings.patch_embedding", patches, restored,
            count, 768, 1152, ref arena, ct);
        observer?.VisionProjection(restored);
        Span<float> positions = arena.Floats(1024 * 1152);
        OxrMath.Vector(context, constants, VisionRoot + "embeddings.position_embedding.weight", positions);
        for (int group = 0; group < atoms; group++) for (int member = 0; member < 4; member++)
        {
            ct.ThrowIfCancellationRequested(); OxrImageProcessing.PositionCoordinates(group, member, gw, out int y, out int x);
            int row = group * 4 + member;
            for (int d = 0; d < 1152; d++) restored[row * 1152 + d] += OxrImageProcessing.Bicubic(positions, y, x, gh, gw, d);
        }
        observer?.VisionPosition(restored);
        for (int group = 0; group < atoms; group++)
        {
            restored.Slice(order[group] * 4608, 4608).CopyTo(hidden.Slice(group * 4608, 4608));
            for (int member = 0; member < 4; member++)
            {
                OxrImageProcessing.PositionCoordinates(order[group], member, gw, out int y, out int x);
                for (int f = 0; f < 18; f++)
                {
                    float inv = 1f / MathF.Pow(10000f, (2f * f) / 36f);
                    int offset = (group * 4 + member) * 36 + f;
                    float ay = y * inv, ax = x * inv;
                    cosine[offset] = MathF.Cos(ay); sine[offset] = MathF.Sin(ay);
                    cosine[offset + 18] = MathF.Cos(ax); sine[offset + 18] = MathF.Sin(ax);
                }
            }
        }
        arena.Reset(temporaries);
        Span<float> normalized = arena.Floats(count * 1152), q = arena.Floats(count * 1152), k = arena.Floats(count * 1152);
        Span<float> v = arena.Floats(count * 1152), attended = arena.Floats(count * 1152), branch = arena.Floats(count * 1152);
        Span<float> ff = arena.Floats(count * 4304);
        for (int layer = 0; layer < 27; layer++)
        {
            ct.ThrowIfCancellationRequested(); string prefix = VisionRoot + "encoder.layers." + layer + ".";
            OxrMath.Norm(context, constants, prefix + "layer_norm1", hidden, normalized, count, 1152, 1e-6f, false, ref arena, ct);
            OxrMath.Affine(context, kernels, constants, prefix + "self_attn.q_proj", normalized, q, count, 1152, 1152, ref arena, ct);
            OxrMath.Affine(context, kernels, constants, prefix + "self_attn.k_proj", normalized, k, count, 1152, 1152, ref arena, ct);
            OxrMath.Affine(context, kernels, constants, prefix + "self_attn.v_proj", normalized, v, count, 1152, 1152, ref arena, ct);
            Rotate(q, cosine, sine, count, 16, 72, ct); Rotate(k, cosine, sine, count, 16, 72, ct);
            // fullatt_block_indexes is null in the pinned config: every layer attends globally.
            OxrMath.Attention(kernels, q, k, v, attended, count, count, 16, 16, 72, 0, false, ref arena, ct);
            OxrMath.Affine(context, kernels, constants, prefix + "self_attn.out_proj", attended, branch, count, 1152, 1152, ref arena, ct);
            OxrMath.Add(hidden, branch, ct);
            OxrMath.Norm(context, constants, prefix + "layer_norm2", hidden, normalized, count, 1152, 1e-6f, false, ref arena, ct);
            OxrMath.Affine(context, kernels, constants, prefix + "mlp.fc1", normalized, ff, count, 1152, 4304, ref arena, ct);
            for (int i = 0; i < ff.Length; i++)
            {
                if ((i & 4095) == 0) ct.ThrowIfCancellationRequested(); float x = ff[i];
                ff[i] = .5f * x * (1f + MathF.Tanh(.7978845608028654f * (x + .044715f * x * x * x)));
            }
            OxrMath.Affine(context, kernels, constants, prefix + "mlp.fc2", ff, branch, count, 4304, 1152, ref arena, ct);
            OxrMath.Add(hidden, branch, ct);
            if (observer is not null)
            {
                Restore(hidden, restored, order); observer.VisionHidden(layer, restored);
            }
        }
        Restore(hidden, restored, order);
        // Upstream computes post_layernorm for last_hidden_state, but the tokenizer consumes
        // hidden_states[-1]. Applying that norm here would change the actual visual tokens.
        arena.Reset(temporaries);
        Span<float> probabilities = arena.Floats(atoms * 65536);
        OxrMath.Linear(context, kernels, constants, "visual_tokenizer.head.0.weight", restored, probabilities,
            atoms, 4608, 65532, ref arena, ct, 65536);
        OxrMath.Norm(context, constants, "visual_tokenizer.head.1", probabilities, probabilities,
            atoms, 65532, 1e-5f, false, ref arena, ct, 65536);
        for (int atom = 0; atom < atoms; atom++)
        {
            ct.ThrowIfCancellationRequested(); OxrMath.Softmax(probabilities.Slice(atom * 65536, 65532));
            probabilities.Slice(atom * 65536 + 65532, 4).Clear();
        }
        observer?.VisualProbabilities(probabilities);
        OxrMath.SoftVisualEmbeddings(context, kernels, constants, probabilities, fused, atoms, ref arena, ct);
        observer?.VisualEmbeddings(fused);
        ct.ThrowIfCancellationRequested(); arena.Reset(start);
        return (height, width);
    }

    internal static void Text(InferenceContext context, OxrProjection kernels, OxrConstants constants,
        ReadOnlySpan<float> embeddings, ReadOnlySpan<int> ids, int baseOffset, Span<float> logits,
        int generatedStep, OxrObserver? observer, ref OxrArena arena, CancellationToken ct)
    {
        int start = arena.Mark, rows = ids.Length, total = checked(baseOffset + rows);
        if (rows < 1 || embeddings.Length != rows * 1024 || logits.Length != 151936 || baseOffset != context.Cache.ValidTokenCount)
            throw new ArgumentException("OXR text/cache input shape.");
        context.Cache.EnsureCapacity(total);
        Span<float> hidden = arena.Floats(rows * 1024), normalized = arena.Floats(rows * 1024);
        embeddings.CopyTo(hidden); observer?.TextHidden(generatedStep, 0, hidden);
        Span<float> q = arena.Floats(rows * 2048), keys = arena.Floats(total * 1024), values = arena.Floats(total * 1024);
        Span<float> attended = arena.Floats(rows * 2048), branch = arena.Floats(rows * 1024);
        Span<float> gate = arena.Floats(rows * 3072), up = arena.Floats(rows * 3072);
        Span<float> cosine = arena.Floats(rows * 64), sine = arena.Floats(rows * 64);
        for (int row = 0; row < rows; row++) for (int f = 0; f < 64; f++)
        {
            float inv = 1f / MathF.Pow(1000000f, 2f * f / 128f), angle = (baseOffset + row) * inv;
            cosine[row * 64 + f] = MathF.Cos(angle); sine[row * 64 + f] = MathF.Sin(angle);
        }
        Span<float> newKeys = keys[(baseOffset * 1024)..], newValues = values[(baseOffset * 1024)..];
        for (int layer = 0; layer < 28; layer++)
        {
            ct.ThrowIfCancellationRequested(); string prefix = "llm.model.layers." + layer + ".";
            OxrMath.Norm(context, constants, prefix + "input_layernorm", hidden, normalized, rows, 1024, 1e-6f, true, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "self_attn.q_proj.weight", normalized, q, rows, 1024, 2048, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "self_attn.k_proj.weight", normalized, newKeys, rows, 1024, 1024, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "self_attn.v_proj.weight", normalized, newValues, rows, 1024, 1024, ref arena, ct);
            OxrMath.Norm(context, constants, prefix + "self_attn.q_norm", q, q, rows * 16, 128, 1e-6f, true, ref arena, ct);
            OxrMath.Norm(context, constants, prefix + "self_attn.k_norm", newKeys, newKeys, rows * 8, 128, 1e-6f, true, ref arena, ct);
            Rotate(q, cosine, sine, rows, 16, 128, ct); Rotate(newKeys, cosine, sine, rows, 8, 128, ct);
            context.Cache.WriteKeys(layer, baseOffset, MemoryMarshal.AsBytes(newKeys));
            context.Cache.WriteValues(layer, baseOffset, MemoryMarshal.AsBytes(newValues));
            if (baseOffset != 0)
            {
                context.Cache.ReadKeys(layer, 0, MemoryMarshal.AsBytes(keys[..(baseOffset * 1024)]));
                context.Cache.ReadValues(layer, 0, MemoryMarshal.AsBytes(values[..(baseOffset * 1024)]));
            }
            OxrMath.Attention(kernels, q, keys, values, attended, rows, total, 16, 8, 128, baseOffset, true, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "self_attn.o_proj.weight", attended, branch, rows, 2048, 1024, ref arena, ct);
            OxrMath.Add(hidden, branch, ct);
            OxrMath.Norm(context, constants, prefix + "post_attention_layernorm", hidden, normalized, rows, 1024, 1e-6f, true, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "mlp.gate_proj.weight", normalized, gate, rows, 1024, 3072, ref arena, ct);
            OxrMath.Linear(context, kernels, constants, prefix + "mlp.up_proj.weight", normalized, up, rows, 1024, 3072, ref arena, ct);
            for (int i = 0; i < gate.Length; i++)
            {
                if ((i & 4095) == 0) ct.ThrowIfCancellationRequested(); float x = gate[i];
                gate[i] = (x / (1f + MathF.Exp(-x))) * up[i];
            }
            OxrMath.Linear(context, kernels, constants, prefix + "mlp.down_proj.weight", gate, branch, rows, 3072, 1024, ref arena, ct);
            OxrMath.Add(hidden, branch, ct);
            // Hugging Face hidden_states has the inputs to blocks0..27 and final norm.
            if (layer != 27) observer?.TextHidden(generatedStep, layer + 1, hidden);
        }
        OxrMath.Norm(context, constants, "llm.model.norm", hidden, normalized, rows, 1024, 1e-6f, true, ref arena, ct);
        observer?.TextHidden(generatedStep, 28, normalized);
        OxrMath.Linear(context, kernels, constants, "llm.lm_head.weight", normalized[^1024..], logits, 1, 1024, 151936, ref arena, ct);
        observer?.Logits(generatedStep, logits);
        ct.ThrowIfCancellationRequested(); context.Cache.WriteTokenIds(baseOffset, ids);
        context.Cache.AdvanceTo(total); arena.Reset(start);
    }

    private static void Restore(ReadOnlySpan<float> hidden, Span<float> restored, ReadOnlySpan<int> order)
    {
        for (int group = 0; group < order.Length; group++) hidden.Slice(group * 4608, 4608).CopyTo(restored.Slice(order[group] * 4608, 4608));
    }

    private static void Rotate(Span<float> states, ReadOnlySpan<float> cosine, ReadOnlySpan<float> sine,
        int rows, int heads, int headDim, CancellationToken ct)
    {
        int half = headDim / 2;
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested();
            for (int head = 0; head < heads; head++) for (int d = 0; d < half; d++)
            {
                int i = (row * heads + head) * headDim + d;
                float a = states[i], b = states[i + half], c = cosine[row * half + d], s = sine[row * half + d];
                states[i] = a * c - b * s; states[i + half] = b * c + a * s;
            }
        }
    }
}
