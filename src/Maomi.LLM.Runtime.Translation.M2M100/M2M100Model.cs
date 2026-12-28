using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels.Scalar;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal readonly ref partial struct M2M100Model(
    InferenceContext borrowedContext, CpuKernelDispatch kernels, M2M100Weights weights, M2M100Constants constants,
    M2M100Buffers borrowedBuffers, TranslationKvBuffer cross, int sourceCount, IM2M100Trace? trace, CancellationToken ct,
    Float32ParallelProjection? parallel, CompactDecoderProjection? packed)
{
    private readonly InferenceContext context = borrowedContext;
    private readonly M2M100Buffers buffers = borrowedBuffers;
    private Span<float> Cross(int layer, bool value)
    {
        int stride = sourceCount * HiddenSize;
        return cross.Span.Slice((2 * layer + (value ? 1 : 0)) * stride, stride);
    }

    internal void Encode(ReadOnlySpan<int> ids)
    {
        var hidden = buffers.Hidden(HiddenBuffer.Hidden, sourceCount);
        Embed(ids, 0, hidden);
        Values("encoder-embedding-position", hidden);
        for (int i = 0; i < weights.Encoder.Length; i++)
        {
            Checkpoint(M2M100Checkpoint.EncoderLayer, i);
            var layer = weights.Encoder[i];
            SelfAttention(layer.Self, i, sourceCount, cachedPosition: null, causal: false);
            FeedForward(layer, sourceCount);
            if (i == 0) Values("encoder-layer0", hidden);
        }
        var final = buffers.Hidden(HiddenBuffer.Normalized, sourceCount);
        Normalize(weights.EncoderNorm, hidden, final, sourceCount);
        Values("encoder-final", final);
        // All decoder steps use the same unpadded source. Split its K/V once
        // into operation-owned head-major storage before yielding.
        // Cross now becomes persistent. Use the dead hidden state as the
        // projection destination so no later projection overwrites earlier K/V.
        var projected = hidden;
        for (int layer = 0; layer < weights.Decoder.Length; layer++)
        {
            var attention = weights.Decoder[layer].Cross!;
            Project(attention.Key, final, projected, sourceCount);
            Reorder(projected, Cross(layer, false), sourceCount, merge: false);
            Project(attention.Value, final, projected, sourceCount);
            Reorder(projected, Cross(layer, true), sourceCount, merge: false);
        }
    }

    internal int Decode(int token, int position, int? forced, VocabularyBatch.Request? vocabulary = null)
    {
        Span<int> id = stackalloc int[] { token };
        // Even a forced token needs this step's self K/V. Only the final
        // vocabulary scan (128112 x 1024 floats) can be omitted.
        bool project = !forced.HasValue || trace?.CaptureValues == true;
        var logits = DecoderForward(id, position, project, vocabulary);
        // Tracing also validates logits on forced steps. A pending row has already
        // consumed its input and must resume at selection, without another KV write.
        int next = logits.IsEmpty ? VocabularyBatch.Pending : Select(logits);
        ct.ThrowIfCancellationRequested();
        context.Cache.WriteTokenIds(position, id);
        context.Cache.AdvanceTo(position + 1);
        return forced ?? next;
    }

    internal int CompleteVocabulary(VocabularyBatch.Request request)
    {
        var batch = request.Owner;
        if (batch.TryJoin(request))
        {
            bool success = false;
            try
            {
                if (constants.Packed![weights.Shared] is { } matrix)
                {
                    for (int col = batch.ClaimColumn(); col < VocabularySize; col = batch.ClaimColumn())
                    {
                        int width = Math.Min(VocabularyBatch.Chunk, VocabularySize - col);
                        var tile = matrix.AsSpan(col * (HiddenSize + 1), width * (HiddenSize + 1));
                        var scores = buffers.Logits[..(width * batch.Rows)];
                        CompactDecoderProjection.ProjectVocabulary(tile, batch.Inputs, scores, batch.Rows, ct);
                        batch.Reduce(col, width, scores);
                    }
                    success = true;
                }
                else
                {
                    // An out-of-range activation makes the whole tile retry on the original FP32 rows.
                    success = batch.TryFilter(context, request.Workers, ct);
                }
            }
            finally { batch.Leave(success); }
        }
        ct.ThrowIfCancellationRequested();
        int result = request.Result;
        if (result != VocabularyBatch.RetryIndividually) return result;
        var logits = buffers.Logits;
        Multiply(weights.Shared, request.Hidden, logits, 1);
        return Select(logits);
    }

    private int Select(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(logits[i]))
                throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite M2M100 output logit.", "model.shared.weight");
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    /// <summary>Test-only causal forward on the entire second prefix. It never accesses the self cache.</summary>
    internal void TraceFullSecondStep(int firstSample)
    {
        Span<int> ids = stackalloc int[] { DecoderStartId, firstSample };
        Values("decoder-second-full-prefix-logits", DecoderForward(ids, cachedPosition: null));
    }

    private Span<float> DecoderForward(scoped ReadOnlySpan<int> ids, int? cachedPosition, bool project = true,
        VocabularyBatch.Request? vocabulary = null)
    {
        int rows = ids.Length;
        var hidden = buffers.Hidden(HiddenBuffer.Hidden, rows);
        Embed(ids, cachedPosition ?? 0, hidden);
        for (int i = 0; i < weights.Decoder.Length; i++)
        {
            if (cachedPosition.HasValue) Checkpoint(M2M100Checkpoint.DecoderLayer, i);
            var layer = weights.Decoder[i];
            SelfAttention(layer.Self, i, rows, cachedPosition, causal: !cachedPosition.HasValue);
            CrossAttention(layer.Cross!, i, rows, cachedPosition);
            FeedForward(layer, rows);
        }
        var normalized = buffers.Hidden(HiddenBuffer.Normalized, rows);
        Normalize(weights.DecoderNorm, hidden, normalized, rows);
        if (cachedPosition == 0) Values("decoder-first-hidden", normalized);
        if (!project || vocabulary?.TrySubmit(normalized[^HiddenSize..]) == true) return default;
        var logits = buffers.Logits;
        Multiply(weights.Shared, normalized[^HiddenSize..], logits, 1);
        if (cachedPosition is 0 or 1)
            Values(cachedPosition == 0 ? "decoder-first-logits" : "decoder-second-logits", logits);
        return logits;
    }

    private void SelfAttention(M2M100Weights.Attention attention, int layer, int rows, int? cachedPosition, bool causal)
    {
        var normalized = PreNormalize(attention.Norm, rows);
        int keys = cachedPosition + 1 ?? rows;
        var key = buffers.Hidden(HiddenBuffer.Key, keys);
        var value = buffers.Hidden(HiddenBuffer.Value, keys);
        int currentStart = (keys - rows) * HiddenSize;
        Project(attention.Key, normalized, key[currentStart..], rows);
        Project(attention.Value, normalized, value[currentStart..], rows);
        if (cachedPosition is int position)
        {
            // Core tracks initialized extents independently for each layer. Read only after both appends.
            ct.ThrowIfCancellationRequested();
            context.Cache.WriteKeys(layer, position, MemoryMarshal.AsBytes(key[currentStart..]));
            context.Cache.WriteValues(layer, position, MemoryMarshal.AsBytes(value[currentStart..]));
            // The just-projected row is already present in each destination.
            if (position > 0)
            {
                context.Cache.ReadKeys(layer, 0, MemoryMarshal.AsBytes(key[..currentStart]));
                context.Cache.ReadValues(layer, 0, MemoryMarshal.AsBytes(value[..currentStart]));
            }
            if (CaptureLayer(layer) && position < 2)
            {
                string prefix = $"decoder-{(position == 0 ? "first" : "second")}-layer{layer}-self";
                Values(prefix + "-k", key);
                Values(prefix + "-v", value);
            }
        }
        var kh = buffers.Hidden(HiddenBuffer.HeadKey, keys);
        var vh = buffers.Hidden(HiddenBuffer.HeadValue, keys);
        Reorder(key, kh, keys, merge: false);
        Reorder(value, vh, keys, merge: false);
        Attend(attention, normalized, kh, vh, rows, keys, causal);
    }

    private void CrossAttention(M2M100Weights.Attention attention, int layer, int rows, int? position)
    {
        var key = Cross(layer, false);
        var value = Cross(layer, true);
        if (position == 0 && CaptureLayer(layer))
        {
            // Frozen diagnostics expose the original token-major format.
            var tokenMajor = buffers.Hidden(HiddenBuffer.Projected, sourceCount);
            Reorder(key, tokenMajor, sourceCount, merge: true);
            Values($"decoder-first-layer{layer}-cross-k", tokenMajor);
            Reorder(value, tokenMajor, sourceCount, merge: true);
            Values($"decoder-first-layer{layer}-cross-v", tokenMajor);
        }
        Attend(attention, PreNormalize(attention.Norm, rows), key, value, rows, sourceCount, causal: false);
    }

    private void Attend(M2M100Weights.Attention attention, ReadOnlySpan<float> normalized,
        ReadOnlySpan<float> kh, ReadOnlySpan<float> vh, int rows, int keys, bool causal)
    {
        var q = buffers.Hidden(HiddenBuffer.Query, rows);
        Project(attention.Query, normalized, q, rows);
        var qh = buffers.Hidden(HiddenBuffer.HeadQuery, rows);
        Reorder(q, qh, rows, merge: false);
        var attended = buffers.Hidden(HiddenBuffer.Attended, rows);
        Span<float> scores = stackalloc float[MaximumSourceTokens];
        // No source padding mask: each request is unpadded, including literal pad IDs with attention mask 1.
        if (rows == 1 && !causal)
            M2M100DecoderAttention.Run(kernels, qh, kh, vh, attended, scores, keys, ct);
        else
            DenseHeadAttention.Run(kernels, qh, kh, vh, attended, scores, AttentionHeads, rows, keys,
                HeadWidth, causal, .125f, ct);
        var merged = buffers.Hidden(HiddenBuffer.Merged, rows);
        Reorder(attended, merged, rows, merge: true);
        ProjectResidual(attention.Output, merged, rows);
    }

    // Core KV and projection rows use [token, head, channel]. Attention takes [head, token, channel].
    private void Reorder(ReadOnlySpan<float> input, Span<float> output, int rows, bool merge)
    {
        if (rows == 1)
        {
            ct.ThrowIfCancellationRequested();
            input.CopyTo(output);
            return;
        }
        for (int head = 0; head < AttentionHeads; head++)
        {
            ct.ThrowIfCancellationRequested();
            for (int row = 0; row < rows; row++)
            {
                int tokenOffset = row * HiddenSize + head * HeadWidth;
                int headOffset = (head * rows + row) * HeadWidth;
                input.Slice(merge ? headOffset : tokenOffset, HeadWidth)
                    .CopyTo(output.Slice(merge ? tokenOffset : headOffset, HeadWidth));
            }
        }
    }

    private void FeedForward(M2M100Weights.Layer layer, int rows)
    {
        var normalized = PreNormalize(layer.FeedForwardNorm, rows);
        var ff = buffers.FeedForward(rows);
        Project(layer.Fc1, normalized, ff, rows, relu: true);
        ProjectResidual(layer.Fc2, ff, rows);
    }

    private Span<float> PreNormalize(M2M100Weights.Pair norm, int rows)
    {
        var normalized = buffers.Hidden(HiddenBuffer.Normalized, rows);
        Normalize(norm, buffers.Hidden(HiddenBuffer.Hidden, rows), normalized, rows);
        return normalized;
    }

    private void ProjectResidual(M2M100Weights.Pair projection, ReadOnlySpan<float> input, int rows)
    {
        var hidden = buffers.Hidden(HiddenBuffer.Hidden, rows);
        var projected = buffers.Hidden(HiddenBuffer.Projected, rows);
        Project(projection, input, projected, rows);
        // At this point both attention and FFN have consumed their pre-normalized input.
        var sum = buffers.Hidden(HiddenBuffer.Normalized, rows);
        TensorOps.AddResidual(hidden, projected, sum, ct);
        sum.CopyTo(hidden);
    }

    private bool CaptureLayer(int layer) => trace?.CaptureValues == true && (layer == 0 || layer == weights.Decoder.Length - 1);
    private void Values(string name, ReadOnlySpan<float> values)
    {
        if (trace?.CaptureValues == true) trace.Values(name, values);
        ct.ThrowIfCancellationRequested();
    }
    private void Checkpoint(M2M100Checkpoint checkpoint, int index)
    {
        trace?.Checkpoint(checkpoint, index);
        ct.ThrowIfCancellationRequested();
    }
}
