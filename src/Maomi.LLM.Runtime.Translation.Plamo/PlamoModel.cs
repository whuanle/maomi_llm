using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Causal PLaMo computation with unrotated template keys and per-request Core KV.</summary>
internal readonly ref partial struct PlamoModel(InferenceContext context, CpuKernelDispatch kernels,
    PlamoWeights weights, PlamoConstants constants, PlamoBuffers buffers, IPlamoTrace? trace, CancellationToken ct,
    Bf16ParallelProjection? parallel, ParallelAttention? attention, QuantizedMatrices? quant)
{
    private readonly InferenceContext context = context;
    private readonly PlamoBuffers buffers = buffers;

    internal void Prefill(PlamoPreparedPrompt encoded, int cacheStart = 0)
    {
        var ids = encoded.InputIds;
        var template = trace is null && kernels.Mode == CpuKernelMode.Avx2 && kernels.UsesFma
            ? constants.Templates.Acquire(encoded.TemplateIds, ids) : null;
        try
        {
            int past = template?.Restore(context.Cache, cacheStart, ct) ?? 0;
            Forward(ids.AsSpan(past), past, tracePrefix: trace is null ? null : "prefill", cacheStart: cacheStart);
            if (past == 0) template?.Publish(context.Cache, cacheStart, ct);
        }
        finally
        {
            template?.ReleaseWriter();
        }
    }

    internal void Forward(scoped ReadOnlySpan<int> ids, int past, bool writeCache = true, string? tracePrefix = null,
        int cacheStart = 0, scoped ReadOnlySpan<BatchRow> batch = default)
    {
        ct.ThrowIfCancellationRequested();
        if (trace?.CaptureValues != true) tracePrefix = null;
        int rows = ids.Length, total = checked(past + rows);
        if (rows < 1 || rows > PlamoBuffers.Rows || total > PlamoBuffers.CacheRows || past < 0 || (!writeCache && past != 0))
            throw new ArgumentOutOfRangeException(nameof(ids));
        if (!batch.IsEmpty && (batch.Length != rows || rows > 3 || !writeCache || past != 0 || trace is not null))
            throw new ArgumentException("Invalid batched decoder input.", nameof(batch));
        if (writeCache && context.Cache.ValidTokenCount != cacheStart + past) throw new InvalidOperationException("Noncontiguous PLaMo forward.");
        var hidden = buffers.Hidden(rows); var norm = buffers.Norm(rows); var projected = buffers.Projected(rows);
        var query = buffers.Query(rows); var attended = buffers.Attended(rows); var fused = buffers.Qkv(rows);
        var key = buffers.Key(rows); var value = buffers.Value(rows);
        var cachedK = buffers.CachedKeys(total); var cachedV = buffers.CachedValues(total);
        Embed(ids, hidden); Capture(tracePrefix, "model.embed_tokens.output", hidden);
        if (writeCache) context.Cache.EnsureCapacity(cacheStart + total);
        for (int layer = 0; layer < Layers; layer++)
        {
            ct.ThrowIfCancellationRequested(); var w = weights.Layers[layer];
            string? name = tracePrefix == "prefill" && layer is 0 or 7 or 15 ? $"prefill.model.layers.layers.{layer}." : null;
            Capture(name, "pre_mixer_norm.input", hidden);
            Normalize(w.PreMixer, hidden, norm, HiddenSize, 1f); Capture(name, "pre_mixer_norm.output", norm);
            Capture(name, "mixer.qkv_proj.input", norm); Project(w.Qkv, norm, fused, rows);
            Capture(name, "mixer.qkv_proj.output", fused);
            for (int row = 0; row < rows; row++)
            {
                var current = fused.Slice(row * PlamoBuffers.QkvWidth, PlamoBuffers.QkvWidth);
                current[..PlamoBuffers.QueryWidth].CopyTo(query.Slice(row * PlamoBuffers.QueryWidth, PlamoBuffers.QueryWidth));
                current.Slice(PlamoBuffers.QueryWidth, HeadWidth).CopyTo(key.Slice(row * HeadWidth, HeadWidth));
                current.Slice(PlamoBuffers.QueryWidth + HeadWidth, HeadWidth).CopyTo(value.Slice(row * HeadWidth, HeadWidth));
            }
            // Q is token-major here; reference hook arrays are head-major and tests transpose them explicitly.
            Capture(name, "mixer.q_norm.input", query); Capture(name, "mixer.k_norm.input", key);
            Normalize(w.QNorm, query, query, HeadWidth, 1f); Normalize(w.KNorm, key, key, HeadWidth, 1f);
            Capture(name, "mixer.q_norm.output", query); Capture(name, "mixer.k_norm.output", key);
            if (!batch.IsEmpty)
            {
                // PLaMo stores unrotated keys. Apply the layer's local/global
                // rotation only to the gathered prefix of this sequence.
                context.Cache.WriteKeys(layer, cacheStart, MemoryMarshal.AsBytes(key));
                context.Cache.WriteValues(layer, cacheStart, MemoryMarshal.AsBytes(value));
                for (int r = 0; r < rows; r++)
                {
                    var item = batch[r];
                    int length = item.Past + 1;
                    var k = buffers.CachedKeys(length);
                    var v = buffers.CachedValues(length);
                    item.Gather(context.Cache, layer, k, v, key.Slice(r * HeadWidth, HeadWidth), value.Slice(r * HeadWidth, HeadWidth));
                    var q = query.Slice(r * PlamoBuffers.QueryWidth, PlamoBuffers.QueryWidth);
                    Rotate(q, 1, QueryHeads, item.Past, layer is 7 or 15);
                    Rotate(k, length, KvHeads, 0, layer is 7 or 15);
                    Attend(q, k, v, attended.Slice(r * PlamoBuffers.QueryWidth, PlamoBuffers.QueryWidth), 1, length, item.Past);
                }
            }
            else
            {
                int prefixFloats = past * HeadWidth;
                if (past != 0)
                {
                    context.Cache.ReadKeys(layer, cacheStart, MemoryMarshal.AsBytes(cachedK[..prefixFloats]));
                    context.Cache.ReadValues(layer, cacheStart, MemoryMarshal.AsBytes(cachedV[..prefixFloats]));
                }
                key.CopyTo(cachedK[prefixFloats..]); value.CopyTo(cachedV[prefixFloats..]);
                if (writeCache)
                {
                    context.Cache.WriteKeys(layer, cacheStart + past, MemoryMarshal.AsBytes(key));
                    context.Cache.WriteValues(layer, cacheStart + past, MemoryMarshal.AsBytes(value));
                }
                if (tracePrefix is not null)
                {
                    Capture(tracePrefix, $"cache.{layer}.unrotatedK", cachedK);
                    Capture(tracePrefix, $"cache.{layer}.V", cachedV);
                }
                ct.ThrowIfCancellationRequested();
                bool global = layer is 7 or 15;
                Rotate(query, rows, QueryHeads, past, global); Rotate(cachedK, total, KvHeads, 0, global);
                if (tracePrefix is not null && layer is 0 or 7 or 15) Capture(tracePrefix, $"cache.{layer}.rotatedScratchK", cachedK);
                // All K/V rows are already staged for this layer.
                // Only the last prompt row feeds the vocabulary head. Diagnostics
                // still receive every intermediate row of the complete prefix.
                if (layer == Layers - 1 && rows > 1 && trace?.CaptureValues != true)
                {
                    hidden = hidden[^HiddenSize..];
                    norm = norm[^HiddenSize..];
                    projected = projected[..HiddenSize];
                    query = query[^(QueryHeads * HeadWidth)..];
                    attended = attended[..(QueryHeads * HeadWidth)];
                    rows = 1;
                }
                Attend(query, cachedK, cachedV, attended, rows, total, total - rows);
            }
            Capture(name, "mixer.o_proj.input", attended); Project(w.Output, attended, projected, rows);
            Capture(name, "mixer.o_proj.output", projected); Capture(name, "post_mixer_norm.input", projected);
            Normalize(w.PostMixer, projected, norm, HiddenSize, .2f); Capture(name, "post_mixer_norm.output", norm); Add(hidden, norm);
            Capture(name, "pre_mlp_norm.input", hidden); Normalize(w.PreMlp, hidden, norm, HiddenSize, 1f);
            Capture(name, "pre_mlp_norm.output", norm); Capture(name, "mlp.gate_up_proj.input", norm);
            var gateUp = buffers.GateUp(rows);
            var product = gateUp[..(rows * FeedForwardSize)];
            if (name is not null || (quant?.TryFeedForward(context, w.GateUp, w.GateUp, norm, product, gateUp[product.Length..], rows, false, ct)
                ?? parallel?.TryFeedForward(context, w.GateUp, w.GateUp, norm, product, rows, false, ct)) != true)
            {
                Project(w.GateUp, norm, gateUp, rows); Capture(name, "mlp.gate_up_proj.output", gateUp);
                // Each fused row is [6144 gate,6144 up]. Compact into the front in ascending row order.
                for (int row = 0; row < rows; row++)
                    for (int d = 0; d < FeedForwardSize; d++)
                    {
                        if ((d & 1023) == 0) ct.ThrowIfCancellationRequested();
                        float gate = gateUp[row * 2 * FeedForwardSize + d], up = gateUp[row * 2 * FeedForwardSize + FeedForwardSize + d];
                        gateUp[row * FeedForwardSize + d] = (gate / (1f + MathF.Exp(-gate))) * up;
                    }
            }
            Capture(name, "mlp.down_proj.input", product);
            Project(w.Down, product, projected, rows); Capture(name, "mlp.down_proj.output", projected);
            Capture(name, "post_mlp_norm.input", projected);
            Normalize(w.PostMlp, projected, norm, HiddenSize, (float)(1.0 / Math.Pow(5, 1.5)));
            Capture(name, "post_mlp_norm.output", norm); Add(hidden, norm);
            trace?.Checkpoint(PlamoCheckpoint.Layer, layer); ct.ThrowIfCancellationRequested();
        }
        Capture(tracePrefix, "model.norm.input", hidden); Normalize(weights.FinalNorm, hidden, norm, HiddenSize, 1f);
        Capture(tracePrefix, "model.norm.output", norm);
        int outputRows = batch.IsEmpty ? 1 : rows;
        var logits = buffers.BatchLogits(outputRows);
        Project(weights.Head, norm[^(outputRows * HiddenSize)..], logits, outputRows);
        RequireFinite(logits); Capture(tracePrefix, "logits", logits);
        if (writeCache) { context.Cache.WriteTokenIds(cacheStart + past, ids); context.Cache.AdvanceTo(cacheStart + total); }
        ct.ThrowIfCancellationRequested();
    }
    private void Attend(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int rows, int total, int past)
    {
        RequireFinite(query); RequireFinite(keys); RequireFinite(values);
        if (attention?.TryRun(query, keys, values, output, rows, total, ct) == true) return;
        AttendRows(kernels, query, keys, values, output, buffers.Scores[..total], rows, past, ct);
    }

    internal static void AttendRows(CpuKernelDispatch kernels, ReadOnlySpan<float> query,
        ReadOnlySpan<float> keys, ReadOnlySpan<float> values, Span<float> output, Span<float> scores,
        int rows, int past, CancellationToken ct)
    {
        if (GroupedAttention.TryRun(kernels, query, keys, values, output, scores, rows, past,
            kvHeads: 1, index: false, ct)) return;
        float scale = 1f / MathF.Sqrt(HeadWidth);
        for (int row = 0; row < rows; row++)
            for (int head = 0; head < QueryHeads; head++)
            {
                ct.ThrowIfCancellationRequested();
                // Source always supplies an explicit lower-right causal mask. All positions <671 are inside its 2048 window.
                int visible = past + row + 1; var q = query.Slice((row * QueryHeads + head) * HeadWidth, HeadWidth);
                double max = double.NegativeInfinity;
                for (int t = 0; t < visible; t++)
                {
                    double sum = 0; var k = keys.Slice(t * HeadWidth, HeadWidth);
                    for (int d = 0; d < HeadWidth; d++) sum += (double)q[d] * k[d];
                    scores[t] = (float)(sum * scale); max = Math.Max(max, scores[t]);
                }
                double denominator = 0;
                for (int t = 0; t < visible; t++) { scores[t] = (float)Math.Exp(scores[t] - max); denominator += scores[t]; }
                var target = output.Slice((row * QueryHeads + head) * HeadWidth, HeadWidth);
                HeadValues.Reduce(kernels, values, HeadWidth, scores[..visible], denominator, target, ct);
            }
    }
    private void Add(Span<float> target, ReadOnlySpan<float> addition)
    { for (int i = 0; i < target.Length; i++) { if ((i & 1023) == 0) ct.ThrowIfCancellationRequested(); target[i] += addition[i]; } }
    private void RequireFinite(ReadOnlySpan<float> values) =>
        TranslationActivations.RequireFinite(kernels, values, "Nonfinite PLaMo activation.", ct);

    private void Capture(string? prefix, string suffix, ReadOnlySpan<float> values)
    { if (prefix is not null && trace?.CaptureValues == true) trace.Values(prefix.EndsWith('.') ? prefix + suffix : prefix + "." + suffix, values); ct.ThrowIfCancellationRequested(); }
}
