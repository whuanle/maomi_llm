using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.Scalar;
using static Maomi.LLM.Runtime.Models.DecoderBatch;
using static Maomi.LLM.Runtime.Models.Translation.Marian.MarianVocabularyBatch;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal readonly ref partial struct MarianModel
{
    internal int DecodeBatch(Span<byte> arena, Row row, int token, int position,
        MarianVocabularyBatch.Request vocabulary, CancellationToken ct)
    {
        Span<int> id = stackalloc int[] { token };
        if (row.Status == Stage.New)
        {
            Embed(id, 112, position, row.Hidden, ct);
            row.Prepare(context, position, ct);
            if (row.Submit(vocabulary)) return DecoderBatch.Pending;
            return Decode(arena, token, position, row.Source, null, ct, vocabulary);
        }

        var work = MemoryMarshal.Cast<byte, float>(arena);
        var group = row.Claim();
        if (!group.IsEmpty)
        {
            var hidden = work[..(group.Length * HiddenSize)];
            bool success = false;
            try
            {
                DecodeGroup(group, hidden, work[hidden.Length..], ct);
                success = true;
            }
            catch (Exception e) when (e is ArgumentException or ArithmeticException or
                EngineException { Code: EngineError.InvalidModelSchema })
            {
                // A nonfinite projection can belong to any row. Identify it on replay.
            }
            finally { row.Publish(group.Length, success ? hidden : default); }
        }

        switch (row.Status)
        {
            case Stage.Queued:
            case Stage.Computing:
                return DecoderBatch.Pending;
            case Stage.Retry:
                row.Status = Stage.New;
                return Decode(arena, token, position, row.Source, null, ct, vocabulary);
            case Stage.Ready:
                row.Append(context, id, ct);
                row.Commit();
                if (row.Submitted) return VocabularyBatch.Pending;
                return SelectToken(row.Hidden, work, position, null, vocabulary, ct);
            default:
                throw new InvalidOperationException("Invalid batched decoder state.");
        }
    }

    private void DecodeGroup(ReadOnlySpan<Row?> group, Span<float> hidden, Span<float> scratch, CancellationToken ct)
    {
        for (int i = 0; i < group.Length; i++)
        {
            var row = group[i]!;
            var state = hidden.Slice(i * HiddenSize, HiddenSize);
            lock (row)
            {
                if (row.Status == Stage.Closed) state.Clear();
                else row.Hidden.CopyTo(state);
            }
        }
        for (int layer = 0; layer < 6; layer++)
        {
            int b = 113 + layer * 26;
            AttendGroup(group, hidden, scratch, b, layer, self: true, ct);
            AttendGroup(group, hidden, scratch, b + 10, layer, self: false, ct);
            FeedForward(hidden, scratch, b + 20, group.Length, ct);
        }
    }

    private void AttendGroup(ReadOnlySpan<Row?> group, Span<float> hidden, Span<float> scratch, int b,
        int layer, bool self, CancellationToken ct)
    {
        int rows = group.Length, count = hidden.Length;
        var query = scratch[..count];
        var key = scratch.Slice(count, count);
        var value = scratch.Slice(2 * count, count);
        var attended = scratch.Slice(3 * count, count);
        Affine(b, b + 1, hidden, query, rows, HiddenSize, HiddenSize, ct);
        if (self)
        {
            Affine(b + 2, b + 3, hidden, key, rows, HiddenSize, HiddenSize, ct);
            Affine(b + 4, b + 5, hidden, value, rows, HiddenSize, HiddenSize, ct);
        }

        // Each row is a single query, so its channel order already matches head order.
        // Only the current row needs expanded K/V. Four projection tiles plus two
        // 160-token matrices occupy at most 332 of the existing 512 scratch rows.
        Span<float> scores = stackalloc float[512];
        for (int i = 0; i < rows; i++)
        {
            var row = group[i]!;
            int offset = i * HiddenSize;
            var q = query.Slice(offset, HiddenSize);
            var result = attended.Slice(offset, HiddenSize);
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
                    int size = keys * HiddenSize;
                    var kh = scratch.Slice(4 * count, size);
                    var vh = scratch.Slice(4 * count + size, size);
                    Gather(row, layer, 0, key.Slice(offset, HiddenSize), kh);
                    Gather(row, layer, 1, value.Slice(offset, HiddenSize), vh);
                    DenseHeadAttention.Run(kernels, q, kh, vh, result, scores, 8, 1, keys, 64, false, .125f, ct);
                }
                else
                {
                    DenseHeadAttention.Run(kernels, q, row.Cross(layer, 0), row.Cross(layer, 1), result,
                        scores, 8, 1, row.Source, 64, false, .125f, ct);
                }
            }
        }
        Affine(b + 6, b + 7, attended, query, rows, HiddenSize, HiddenSize, ct);
        TensorOps.AddResidual(hidden, query, key, ct);
        Norm(b + 8, b + 9, key, hidden, rows, ct);
    }
}
