using System.Runtime.InteropServices;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal readonly ref partial struct HunyuanModel
{
    // Each query has exactly one new token. The attention mask, positions and
    // history belong to its sequence. Only dense projections combine requests.
    internal void DecodeBatch(ReadOnlySpan<BatchRow> active, scoped ReadOnlySpan<int> ids)
    {
        int rows = active.Length;
        if (rows is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(active));
        int offset = context.Cache.ValidTokenCount;
        context.Cache.EnsureCapacity(offset + rows);
        var hidden = buffers.Hidden(HunyuanHidden.Hidden, rows);
        var norm = buffers.Hidden(HunyuanHidden.Normalized, rows);
        var query = buffers.Hidden(HunyuanHidden.Query, rows);
        var attended = buffers.Hidden(HunyuanHidden.Attended, rows);
        var projected = buffers.Projected(rows);
        var key = buffers.Key(rows);
        var value = buffers.Value(rows);
        const int kvWidth = KvHeads * HeadWidth;
        Embed(ids, hidden);
        for (int layer = 0; layer < Layers; layer++)
        {
            ct.ThrowIfCancellationRequested();
            var w = weights.Layers[layer];
            Normalize(w.InputNorm, hidden, norm, HiddenSize);
            Project(w.Query, norm, query, rows);
            Project(w.Key, norm, key, rows);
            Project(w.Value, norm, value, rows);
            for (int i = 0; i < rows; i++)
            {
                Rotate(query.Slice(i * HiddenSize, HiddenSize), 1, QueryHeads, active[i].Past);
                Rotate(key.Slice(i * kvWidth, kvWidth), 1, KvHeads, active[i].Past);
            }
            Normalize(w.QueryNorm, query, query, HeadWidth);
            Normalize(w.KeyNorm, key, key, HeadWidth);
            context.Cache.WriteKeys(layer, offset, MemoryMarshal.AsBytes(key));
            context.Cache.WriteValues(layer, offset, MemoryMarshal.AsBytes(value));
            for (int i = 0; i < rows; i++)
            {
                var row = active[i];
                int total = row.Past + 1;
                var k = buffers.CachedKeys(total);
                var v = buffers.CachedValues(total);
                row.Gather(context.Cache, layer, k, v, key.Slice(i * kvWidth, kvWidth), value.Slice(i * kvWidth, kvWidth));
                Attend(query.Slice(i * HiddenSize, HiddenSize), k, v,
                    attended.Slice(i * HiddenSize, HiddenSize), 1, total, row.Past);
            }
            FinishLayer(w, hidden, norm, attended, projected, rows);
        }
        Normalize(weights.FinalNorm, hidden, norm, HiddenSize);
        var logits = buffers.BatchLogits(rows);
        Project(weights.Embedding, norm, logits, rows);
        RequireFinite(logits);
        context.Cache.WriteTokenIds(offset, ids);
        context.Cache.AdvanceTo(offset + rows);
    }
}
