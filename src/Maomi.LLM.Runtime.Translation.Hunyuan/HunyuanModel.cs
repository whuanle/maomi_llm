using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>Causal F32 activations over bounded mapped BF16 or GGUF projections.</summary>
internal readonly ref partial struct HunyuanModel(InferenceContext context, CpuKernelDispatch kernels,
    HunyuanWeights weights, HunyuanConstants constants, HunyuanBuffers buffers, IHunyuanTrace? trace, CancellationToken ct,
    Bf16ParallelProjection? parallel, ParallelAttention? attention, QuantizedMatrices? quant)
{
    private readonly InferenceContext context = context;
    private readonly HunyuanBuffers buffers = buffers;

    internal void Prefill(HunyuanEncodedInput encoded, int cacheStart = 0)
    {
        var ids = encoded.PromptIds;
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

    internal void Forward(scoped ReadOnlySpan<int> ids, int past, bool writeCache = true, string? tracePrefix = null, int cacheStart = 0)
    {
        ct.ThrowIfCancellationRequested();
        if (trace?.CaptureValues != true) tracePrefix = null;
        int rows = ids.Length, total = checked(past + rows);
        if (rows < 1 || rows > HunyuanBuffers.Rows || total > HunyuanBuffers.CacheRows || past < 0 ||
            (!writeCache && past != 0)) throw new ArgumentOutOfRangeException(nameof(ids));
        if (writeCache && context.Cache.ValidTokenCount != cacheStart + past) throw new InvalidOperationException("Noncontiguous forward.");
        var hidden = buffers.Hidden(HunyuanHidden.Hidden, rows);
        var norm = buffers.Hidden(HunyuanHidden.Normalized, rows);
        var query = buffers.Hidden(HunyuanHidden.Query, rows);
        var attended = buffers.Hidden(HunyuanHidden.Attended, rows);
        var projected = buffers.Projected(rows);
        var key = buffers.Key(rows); var value = buffers.Value(rows);
        var cachedK = buffers.CachedKeys(total); var cachedV = buffers.CachedValues(total);
        Embed(ids, hidden);
        Capture(tracePrefix, "embeddings", hidden);
        if (writeCache) context.Cache.EnsureCapacity(cacheStart + total);
        for (int layer = 0; layer < Layers; layer++)
        {
            ct.ThrowIfCancellationRequested();
            var w = weights.Layers[layer];
            Normalize(w.InputNorm, hidden, norm, HiddenSize);
            // The final layer still produces every K/V row for later tokens.
            // Only the last Q and its absolute RoPE position feed the logits.
            bool lastOnly = layer == Layers - 1 && rows > 1 && trace?.CaptureValues != true;
            int queryRows = lastOnly ? 1 : rows;
            if (lastOnly) query = query[^HiddenSize..];
            Project(w.Query, lastOnly ? norm[^HiddenSize..] : norm, query, queryRows);
            Project(w.Key, norm, key, rows); Project(w.Value, norm, value, rows);
            string? name = tracePrefix is not null && layer is 0 or 31 ? $"{tracePrefix}.layer{layer}." : null;
            Capture(name, "q_before_rope", query); Capture(name, "k_before_rope", key);
            Rotate(query, queryRows, QueryHeads, total - queryRows); Rotate(key, rows, KvHeads, past);
            Capture(name, "q_after_rope", query); Capture(name, "k_after_rope", key);
            Normalize(w.QueryNorm, query, query, HeadWidth); Normalize(w.KeyNorm, key, key, HeadWidth);
            Capture(name, "q_after_norm", query); Capture(name, "k_after_norm", key);
            // Read only the current layer, overwriting all gathered scratch before use.
            // Prefix reads and the current rows overwrite the entire valid range.
            int prefixFloats = past * KvHeads * HeadWidth;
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
            Capture(name, "cache_k", cachedK); Capture(name, "cache_v", cachedV);
            // All K/V rows are already staged for this layer.
            // Only the last prompt row feeds the vocabulary head. Diagnostics
            // still receive every intermediate row of the complete prefix.
            if (lastOnly)
            {
                hidden = hidden[^HiddenSize..];
                norm = norm[^HiddenSize..];
                projected = projected[..HiddenSize];
                attended = attended[..(QueryHeads * HeadWidth)];
                rows = 1;
            }
            Attend(query, cachedK, cachedV, attended, rows, total, total - rows);
            FinishLayer(w, hidden, norm, attended, projected, rows);
            Capture(name, "output", hidden);
            trace?.Checkpoint(HunyuanCheckpoint.Layer, layer);
            ct.ThrowIfCancellationRequested();
        }
        Normalize(weights.FinalNorm, hidden, norm, HiddenSize);
        Capture(tracePrefix, "final_norm", norm);
        Project(weights.Embedding, norm[^HiddenSize..], buffers.Logits, 1);
        RequireFinite(buffers.Logits);
        Capture(tracePrefix, "last_logits", buffers.Logits);
        if (writeCache)
        {
            context.Cache.WriteTokenIds(cacheStart + past, ids);
            context.Cache.AdvanceTo(cacheStart + total); // all layers and actual input IDs must cover the entire tail
        }
        ct.ThrowIfCancellationRequested();
    }

    private void FinishLayer(HunyuanWeights.Layer w, Span<float> hidden, Span<float> norm,
        ReadOnlySpan<float> attended, Span<float> projected, int rows)
    {
        Project(w.Output, attended, projected, rows);
        Add(hidden, projected);
        Normalize(w.PostNorm, hidden, norm, HiddenSize);
        var gate = buffers.FeedForward(rows, false); var up = buffers.FeedForward(rows, true);
        if ((quant?.TryFeedForward(context, w.Gate, w.Up, norm, gate, up, rows, false, ct)
                ?? parallel?.TryFeedForward(context, w.Gate, w.Up, norm, gate, rows, false, ct)) != true)
        {
            Project(w.Gate, norm, gate, rows); Project(w.Up, norm, up, rows);
            for (int i = 0; i < gate.Length; i++)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                gate[i] = (gate[i] / (1f + MathF.Exp(-gate[i]))) * up[i];
            }
        }
        Project(w.Down, gate, projected, rows); Add(hidden, projected);
    }

    // Token-major GQA: contiguous groups of four query heads share one KV head.
    // Double reductions avoid overflow; probabilities and all persisted values remain F32.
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
            kvHeads: 4, index: false, ct)) return;
        float scale = 1f / MathF.Sqrt(HeadWidth);
        for (int row = 0; row < rows; row++)
            for (int head = 0; head < QueryHeads; head++)
            {
                ct.ThrowIfCancellationRequested();
                int kvHead = head / (QueryHeads / KvHeads), visible = past + row + 1;
                var q = query.Slice((row * QueryHeads + head) * HeadWidth, HeadWidth);
                double max = double.NegativeInfinity;
                for (int t = 0; t < visible; t++)
                {
                    double sum = 0; var k = keys.Slice((t * KvHeads + kvHead) * HeadWidth, HeadWidth);
                    for (int d = 0; d < HeadWidth; d++) sum += (double)q[d] * k[d];
                    scores[t] = (float)(sum * scale); max = Math.Max(max, scores[t]);
                }
                double denominator = 0;
                for (int t = 0; t < visible; t++) { scores[t] = (float)Math.Exp(scores[t] - max); denominator += scores[t]; }
                var target = output.Slice((row * QueryHeads + head) * HeadWidth, HeadWidth);
                HeadValues.Reduce(kernels, values[(kvHead * HeadWidth)..], KvHeads * HeadWidth, scores[..visible], denominator, target, ct);
            }
    }

    private void Add(Span<float> target, ReadOnlySpan<float> addition)
    {
        for (int i = 0; i < target.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            target[i] += addition[i];
        }
    }
    private void RequireFinite(ReadOnlySpan<float> values) =>
        TranslationActivations.RequireFinite(kernels, values, "Nonfinite Hunyuan activation.", ct);

    private void Capture(string? prefix, string suffix, ReadOnlySpan<float> values)
    {
        if (prefix is not null && trace?.CaptureValues == true)
            trace.Values(prefix.EndsWith('.') ? prefix + suffix : prefix + "." + suffix, values);
        ct.ThrowIfCancellationRequested();
    }
}
