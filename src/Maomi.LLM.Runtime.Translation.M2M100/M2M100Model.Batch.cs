using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;
using static Maomi.LLM.Runtime.Models.DecoderBatch;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal readonly ref partial struct M2M100Model
{
    internal int DecodeBatch(Row row, int token, int position, int? forced, VocabularyBatch.Request vocabulary)
    {
        Span<int> id = stackalloc int[] { token };
        if (row.Status == Stage.New)
        {
            Embed(id, position, row.Hidden);
            row.Prepare(context, position, ct);
            // The forced language step needs the same decoder K/V as any other
            // row, but must never enqueue its hidden state for token selection.
            if (row.Submit(forced.HasValue ? null : vocabulary)) return Pending;
            return Decode(token, position, forced, vocabulary);
        }

        var group = row.Claim();
        if (!group.IsEmpty)
        {
            bool success = false;
            try
            {
                DecodeGroup(group);
                success = true;
            }
            catch (Exception error) when (error is ArgumentException or ArithmeticException)
            {
                // A nonfinite attention input or residual may belong to a peer.
                // Retry each row against its own unmodified transaction.
            }
            finally
            {
                row.Publish(group.Length, success ? buffers.Hidden(HiddenBuffer.Normalized, group.Length) : default);
            }
        }

        switch (row.Status)
        {
            case Stage.Queued:
            case Stage.Computing:
                return Pending;
            case Stage.Retry:
                row.Status = Stage.New;
                return Decode(token, position, forced, vocabulary);
            case Stage.Ready:
                break;
            default:
                throw new InvalidOperationException("Invalid batched decoder state.");
        }

        row.Append(context, id, ct);
        row.Commit();
        if (forced.HasValue) return forced.Value;
        if (row.Submitted || vocabulary.TrySubmit(row.Hidden)) return VocabularyBatch.Pending;
        Multiply(weights.Shared, row.Hidden, buffers.Logits, 1);
        return Select(buffers.Logits);
    }

    private void DecodeGroup(ReadOnlySpan<Row?> group)
    {
        int rows = group.Length;
        var hidden = buffers.Hidden(HiddenBuffer.Hidden, rows);
        for (int i = 0; i < rows; i++)
        {
            var row = group[i]!;
            var state = hidden.Slice(i * HiddenSize, HiddenSize);
            lock (row)
            {
                if (row.Status == Stage.Closed) state.Clear();
                else row.Hidden.CopyTo(state);
            }
        }
        for (int i = 0; i < weights.Decoder.Length; i++)
        {
            var layer = weights.Decoder[i];
            AttendGroup(layer.Self, i, group, self: true);
            AttendGroup(layer.Cross!, i, group, self: false);
            FeedForward(layer, rows);
        }
        Normalize(weights.DecoderNorm, hidden, buffers.Hidden(HiddenBuffer.Normalized, rows), rows);
    }

    private void AttendGroup(M2M100Weights.Attention attention, int layer, ReadOnlySpan<Row?> group, bool self)
    {
        int rows = group.Length;
        var normalized = PreNormalize(attention.Norm, rows);
        if (self)
        {
            Project(attention.Key, normalized, buffers.Hidden(HiddenBuffer.Key, rows), rows);
            Project(attention.Value, normalized, buffers.Hidden(HiddenBuffer.Value, rows), rows);
        }
        var queries = buffers.Hidden(HiddenBuffer.Query, rows);
        Project(attention.Query, normalized, queries, rows);
        var results = buffers.DecoderResults(rows);
        Span<float> scores = stackalloc float[MaximumSourceTokens];
        for (int i = 0; i < rows; i++)
        {
            var row = group[i]!;
            var query = queries.Slice(i * HiddenSize, HiddenSize);
            var result = results.Slice(i * HiddenSize, HiddenSize);
            // Attention lengths and positions are independent even in a shared tile.
            lock (row)
            {
                if (row.Status == Stage.Closed)
                {
                    result.Clear();
                    continue;
                }
                if (self)
                {
                    int keys = row.Position + 1;
                    var currentKey = buffers.Hidden(HiddenBuffer.Key, rows).Slice(i * HiddenSize, HiddenSize);
                    var currentValue = buffers.Hidden(HiddenBuffer.Value, rows).Slice(i * HiddenSize, HiddenSize);
                    if (keys >= 4 && kernels.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
                    {
                        M2M100DecoderAttention.RunSelf(row, layer, query, currentKey, currentValue, result, scores, ct);
                        continue;
                    }
                    var kh = buffers.Hidden(HiddenBuffer.HeadKey, keys);
                    var vh = buffers.Hidden(HiddenBuffer.HeadValue, keys);
                    Gather(row, layer, 0, currentKey, kh);
                    Gather(row, layer, 1, currentValue, vh);
                    M2M100DecoderAttention.Run(kernels, query, kh, vh, result, scores, keys, ct);
                }
                else
                {
                    M2M100DecoderAttention.Run(kernels, query, row.Cross(layer, 0), row.Cross(layer, 1), result,
                        scores, row.Source, ct);
                }
            }
        }
        ProjectResidual(attention.Output, results, rows);
    }
}
