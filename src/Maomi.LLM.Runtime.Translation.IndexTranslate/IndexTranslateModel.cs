using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateWeights;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal readonly ref partial struct IndexTranslateModel(InferenceContext context, CpuKernelDispatch kernels,
    IndexTranslateWeights weights, IndexTranslateConstants constants, IndexTranslateBuffers buffers,
    IndexTranslateLinearState linear, IIndexTranslateTrace? trace, CancellationToken ct,
    Bf16ParallelProjection? parallel, IndexTranslateParallelHeads? parallelHeads, ParallelAttention? attention, QuantizedMatrices? quant)
{
    private readonly InferenceContext context = context;
    private readonly IndexTranslateBuffers buffers = buffers;

    internal void Prefill(IndexTranslateEncodedInput encoded, int cacheStart = 0)
    {
        var ids = encoded.PromptIds;
        var template = trace is null && kernels.Mode == CpuKernelMode.Avx2 && kernels.UsesFma
            ? constants.Templates.Acquire(encoded.TemplateIds, ids) : null;
        try
        {
            int past = template?.Restore(context.Cache, cacheStart, ct) ?? 0;
            Forward(ids.AsSpan(past), past, tracePrefix: trace is null ? null : "prefill", cacheStart: cacheStart, template: template);
            if (past == 0) template?.Publish(context.Cache, cacheStart, ct);
        }
        finally
        {
            template?.ReleaseWriter();
        }
    }

    internal void Forward(scoped ReadOnlySpan<int> ids, int past, bool writeCache = true, string? tracePrefix = null,
        int cacheStart = 0, scoped ReadOnlySpan<BatchRow> batch = default, IndexTranslateLinearState[]? states = null,
        TemplateSnapshot? template = null)
    {
        ct.ThrowIfCancellationRequested();
        int rows = ids.Length, total = checked(past + rows);
        if (rows < 1 || rows > IndexTranslateBuffers.Rows || past < 0 || total > IndexTranslateBuffers.CacheRows || (!writeCache && past != 0))
            throw new ArgumentOutOfRangeException(nameof(ids));
        if (!batch.IsEmpty && (batch.Length != rows || rows > 3 || !writeCache || past != 0 || trace is not null))
            throw new ArgumentException("Invalid batched decoder input.", nameof(batch));
        if (writeCache && context.Cache.ValidTokenCount != cacheStart + past) throw new InvalidOperationException("Noncontiguous IndexTranslate forward.");
        var hidden = buffers.Hidden(rows); var norm = buffers.Norm(rows); var projected = buffers.Projected(rows);
        if (tracePrefix is not null && trace?.CaptureValues == true)
        {
            trace.TokenValues(tracePrefix + ".model.language_model.embed_tokens.input", ids);
            trace.PositionValues(tracePrefix + ".rope.positionIds", constants.PositionIds, past, rows);
            Capture(tracePrefix, "rope.cos", constants.PositionFloats("maomi.rope.cos").Slice(past * 64, rows * 64));
            Capture(tracePrefix, "rope.sin", constants.PositionFloats("maomi.rope.sin").Slice(past * 64, rows * 64));
        }
        Embed(ids, hidden); Capture(tracePrefix, "model.language_model.embed_tokens.output", hidden);
        if (writeCache) context.Cache.EnsureCapacity(cacheStart + total);
        for (int layer = 0, linearIndex = 0; layer < Layers; layer++)
        {
            ct.ThrowIfCancellationRequested(); var w = weights.Blocks[layer];
            string? name = tracePrefix is "prefill" or "decode" && layer is 0 or 3 or 23
                ? $"{tracePrefix}.model.language_model.layers.{layer}." : null;
            Capture(name, "input_layernorm.input", hidden); Normalize(w.InputNorm, hidden, norm, HiddenSize, 1f);
            Capture(name, "input_layernorm.output", norm);
            if (layer % 4 == 3) FullAttention(w, norm, projected, rows, past, layer, writeCache, name, tracePrefix, cacheStart, batch);
            else LinearAttention(w, norm, projected, rows, past, linearIndex++, layer, name, tracePrefix, batch, states, template);
            // All mixer and recurrent state is complete. Only the last row
            // of the final MLP feeds generation, except in full diagnostics.
            if (batch.IsEmpty && layer == Layers - 1 && rows > 1 && trace?.CaptureValues != true)
            {
                hidden = hidden[^HiddenSize..];
                norm = norm[^HiddenSize..];
                projected = projected[^HiddenSize..];
                rows = 1;
            }
            Add(hidden, projected);
            Capture(name, "post_attention_layernorm.input", hidden); Normalize(w.PostNorm, hidden, norm, HiddenSize, 1f);
            Capture(name, "post_attention_layernorm.output", norm);
            var gate = buffers.WideA(rows); var up = buffers.WideB(rows);
            if (name is not null || (quant?.TryFeedForward(context, w.Gate, w.Up, norm, gate, up, rows, true, ct)
                ?? parallel?.TryFeedForward(context, w.Gate, w.Up, norm, gate, rows, true, ct)) != true)
            {
                Capture(name, "mlp.gate_proj.input", norm); Project(w.Gate, norm, gate, rows); Capture(name, "mlp.gate_proj.output", gate);
                Capture(name, "mlp.up_proj.input", norm); Project(w.Up, norm, up, rows); Capture(name, "mlp.up_proj.output", up);
                for (int i = 0; i < gate.Length; i++) { if ((i & 1023) == 0) ct.ThrowIfCancellationRequested(); gate[i] = Silu(gate[i]) * up[i]; }
            }
            Capture(name, "mlp.down_proj.input", gate); Project(w.Down, gate, projected, rows); Capture(name, "mlp.down_proj.output", projected);
            Add(hidden, projected);
            trace?.Checkpoint(IndexTranslateCheckpoint.Layer, layer); ct.ThrowIfCancellationRequested();
        }
        Capture(tracePrefix, "model.language_model.norm.input", hidden); Normalize(weights.FinalNorm, hidden, norm, HiddenSize, 1f);
        Capture(tracePrefix, "model.language_model.norm.output", norm);
        int outputRows = batch.IsEmpty ? 1 : rows;
        var logits = buffers.BatchLogits(outputRows);
        Project(weights.Embedding, norm[^(outputRows * HiddenSize)..], logits, outputRows);
        trace?.ForwardOutput(past, Layers, "logits", logits);
        RequireFinite(logits); Capture(tracePrefix, "logits", logits);
        if (writeCache) { context.Cache.WriteTokenIds(cacheStart + past, ids); context.Cache.AdvanceTo(cacheStart + total); }
        ct.ThrowIfCancellationRequested();
    }
    private void FullAttention(IndexTranslateWeights.Layer w, ReadOnlySpan<float> norm, Span<float> output, int rows,
        int past, int layer, bool writeCache, string? name, string? phase, int cacheStart, scoped ReadOnlySpan<BatchRow> batch)
    {
        int total = past + rows;
        // Only the last row of the final Q/gate and O projections is consumed.
        // Keep all K/V rows, absolute positions, and full diagnostic projections.
        bool lastOnly = batch.IsEmpty && layer == Layers - 1 && rows > 1 && trace?.CaptureValues != true;
        int queryRows = lastOnly ? 1 : rows;
        if (lastOnly) output = output[^HiddenSize..];
        var fused = buffers.WideA(queryRows)[..(queryRows * 4096)]; var mixed = buffers.WideB(rows);
        var query = mixed[..(queryRows * 2048)]; var key = mixed.Slice(rows * 2048, rows * 512);
        var value = mixed.Slice(rows * 2560, rows * 512); var gate = buffers.Z(queryRows); var attended = buffers.Attended(queryRows);
        string? full = name is null ? null : name + "self_attn.";
        Capture(full, "q_proj.input", norm); Project(w.Q, lastOnly ? norm[^HiddenSize..] : norm, fused, queryRows); Capture(full, "q_proj.output", fused);
        Capture(full, "k_proj.input", norm); Project(w.K, norm, key, rows); Capture(full, "k_proj.output", key);
        Capture(full, "v_proj.input", norm); Project(w.V, norm, value, rows); Capture(full, "v_proj.output", value);
        for (int r = 0; r < queryRows; r++) for (int h = 0; h < 8; h++)
        {
            fused.Slice(r * 4096 + h * 512, 256).CopyTo(query.Slice(r * 2048 + h * 256, 256));
            fused.Slice(r * 4096 + h * 512 + 256, 256).CopyTo(gate.Slice(r * 2048 + h * 256, 256));
        }
        if (phase == "prefill") { Capture(full, "interleavedQ", query); Capture(full, "interleavedGate", gate); }
        Capture(full, "q_norm.input", query); Normalize(w.QNorm, query, query, 256, 1f); Capture(full, "q_norm.output", query);
        Capture(full, "k_norm.input", key); Normalize(w.KNorm, key, key, 256, 1f); Capture(full, "k_norm.output", key);
        if (!batch.IsEmpty)
        {
            int cacheLayer = layer / 4;
            for (int r = 0; r < rows; r++)
            {
                var item = batch[r];
                var q = query.Slice(r * HiddenSize, HiddenSize);
                var k = key.Slice(r * 512, 512);
                Rotate(q, 1, 8, item.Past);
                Rotate(k, 1, 2, item.Past);
                int length = item.Past + 1;
                var keys = buffers.CachedKeys(length);
                var values = buffers.CachedValues(length);
                item.Gather(context.Cache, cacheLayer, keys, values, k, value.Slice(r * 512, 512));
                Attend(q, keys, values, attended.Slice(r * HiddenSize, HiddenSize), 1, length, item.Past);
            }
            context.Cache.WriteKeys(cacheLayer, cacheStart, MemoryMarshal.AsBytes(key));
            context.Cache.WriteValues(cacheLayer, cacheStart, MemoryMarshal.AsBytes(value));
        }
        else
        {
            Rotate(query, queryRows, 8, total - queryRows); Rotate(key, rows, 2, past);
            if (phase == "prefill")
            {
                CaptureHeads(full, "qAfterPartialRope", query, queryRows, 8, 256);
                CaptureHeads(full, "kAfterPartialRope", key, rows, 2, 256);
            }
            var cachedK = buffers.CachedKeys(total); var cachedV = buffers.CachedValues(total);
            int prefix = past * 512, coreLayer = layer / 4;
            if (past > 0)
            {
                context.Cache.ReadKeys(coreLayer, cacheStart, MemoryMarshal.AsBytes(cachedK[..prefix]));
                context.Cache.ReadValues(coreLayer, cacheStart, MemoryMarshal.AsBytes(cachedV[..prefix]));
            }
            key.CopyTo(cachedK[prefix..]); value.CopyTo(cachedV[prefix..]);
            if (writeCache)
            {
                context.Cache.WriteKeys(coreLayer, cacheStart + past, MemoryMarshal.AsBytes(key));
                context.Cache.WriteValues(coreLayer, cacheStart + past, MemoryMarshal.AsBytes(value));
                if (trace is not null)
                {
                    context.Cache.ReadKeys(coreLayer, cacheStart, MemoryMarshal.AsBytes(cachedK));
                    context.Cache.ReadValues(coreLayer, cacheStart, MemoryMarshal.AsBytes(cachedV));
                    trace.ForwardState(past, rows, layer, "keys", cachedK, true);
                    trace.ForwardState(past, rows, layer, "values", cachedV, true);
                }
            }
            CaptureHeads(phase, $"cache.{layer}.keys", cachedK, total, 2, 256);
            CaptureHeads(phase, $"cache.{layer}.values", cachedV, total, 2, 256);
            Attend(query, cachedK, cachedV, attended, queryRows, total, total - queryRows);
        }
        for (int i = 0; i < gate.Length; i++) gate[i] = Sigmoid(gate[i]);
        if (phase == "prefill") Capture(full, "sigmoidGate", gate);
        for (int i = 0; i < attended.Length; i++) attended[i] *= gate[i];
        Capture(full, "o_proj.input", attended); Project(w.Output, attended, output, queryRows); Capture(full, "o_proj.output", output);
    }
    private void Rotate(Span<float> values, int rows, int heads, int past)
    {
        var cos = constants.PositionFloats("maomi.rope.cos"); var sin = constants.PositionFloats("maomi.rope.sin");
        for (int r = 0; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested(); int pos = (past + r) * 64;
            for (int h = 0; h < heads; h++)
            {
                var v = values.Slice((r * heads + h) * 256, 256);
                for (int d = 0; d < 32; d++)
                {
                    float a = v[d], b = v[d + 32];
                    v[d] = a * cos[pos + d] - b * sin[pos + d];
                    v[d + 32] = b * cos[pos + d + 32] + a * sin[pos + d + 32];
                }
            }
        }
    }
    private void Attend(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int rows, int total, int past)
    {
        if (attention?.TryRun(query, keys, values, output, rows, total, ct) == true) return;
        AttendRows(kernels, query, keys, values, output, buffers.Scores[..total], rows, past, ct);
    }

    internal static void AttendRows(CpuKernelDispatch kernels, ReadOnlySpan<float> query,
        ReadOnlySpan<float> keys, ReadOnlySpan<float> values, Span<float> output, Span<float> scores,
        int rows, int past, CancellationToken ct)
    {
        if (GroupedAttention.TryRun(kernels, query, keys, values, output, scores, rows, past,
            kvHeads: 2, index: true, ct)) return;
        for (int r = 0; r < rows; r++) for (int h = 0; h < 8; h++)
        {
            ct.ThrowIfCancellationRequested(); int visible = past + r + 1, kvHead = h / 4;
            var q = query.Slice(r * 2048 + h * 256, 256); float maximum = float.NegativeInfinity;
            for (int t = 0; t < visible; t++)
            {
                double sum = 0; var k = keys.Slice(t * 512 + kvHead * 256, 256);
                for (int d = 0; d < 256; d++) sum += (double)q[d] * k[d];
                scores[t] = (float)sum * .0625f; maximum = MathF.Max(maximum, scores[t]);
            }
            double denominator = 0;
            for (int t = 0; t < visible; t++) { scores[t] = MathF.Exp(scores[t] - maximum); denominator += scores[t]; }
            for (int t = 0; t < visible; t++) scores[t] = (float)(scores[t] / denominator);
            var target = output.Slice(r * 2048 + h * 256, 256);
            HeadValues.Reduce(kernels, values[(kvHead * 256)..], 512, scores[..visible], 1, target, ct);
        }
    }
    private void Add(Span<float> target, ReadOnlySpan<float> addition)
    { for (int i = 0; i < target.Length; i++) { if ((i & 1023) == 0) ct.ThrowIfCancellationRequested(); target[i] += addition[i]; } }
    private void RequireFinite(ReadOnlySpan<float> values) =>
        TranslationActivations.RequireFinite(kernels, values, "Nonfinite IndexTranslate activation.", ct);

    private void Capture(string? prefix, string suffix, ReadOnlySpan<float> values)
    { if (prefix is not null && trace?.CaptureValues == true) trace.Values(prefix.EndsWith('.') ? prefix + suffix : prefix + "." + suffix, values); ct.ThrowIfCancellationRequested(); }
    private void CaptureHeads(string? prefix, string suffix, ReadOnlySpan<float> values, int rows, int heads, int width)
    { if (prefix is not null && trace?.CaptureValues == true) trace.HeadValues(prefix.EndsWith('.') ? prefix + suffix : prefix + "." + suffix, values, rows, heads, width); ct.ThrowIfCancellationRequested(); }
    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
    private static float Silu(float x) => x * Sigmoid(x);
}
