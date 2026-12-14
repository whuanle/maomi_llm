using System.Text;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

public static class CtcDecoder
{
    /// <summary>Decode a single sequence of winning classes. Index zero is blank.
    /// The dictionary includes its blank placeholder and any trailing space class.</summary>
    public static OcrRecResult DecodeTop1(ReadOnlySpan<int> indices, ReadOnlySpan<float> scores,
        IReadOnlyList<string> characters, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(characters);
        if (indices.IsEmpty || indices.Length != scores.Length || characters.Count < 2)
            throw new ArgumentException("Expected a nonempty sequence and matching probabilities.");
        cancellationToken.ThrowIfCancellationRequested();
        // Collapse compacts in place. Keep caller-owned outputs available for inspection or reuse.
        Span<int> ids = indices.Length <= 128 ? stackalloc int[indices.Length] : new int[indices.Length];
        Span<float> selected = scores.Length <= 128 ? stackalloc float[scores.Length] : new float[scores.Length];
        for (int i = 0; i < indices.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int id = indices[i];
            if ((uint)id >= (uint)characters.Count || id != 0 && characters[id] == null)
                throw new ArgumentException("Missing CTC character.", nameof(characters));
            if (!float.IsFinite(scores[i]) || scores[i] is < 0 or > 1)
                throw new ArgumentOutOfRangeException(nameof(scores));
            ids[i] = id;
            selected[i] = scores[i];
        }
        return Collapse(ids, selected, characters, cancellationToken);
    }

    internal static OcrRecResult Decode(ReadOnlySpan<float> probabilities, int steps, IReadOnlyList<string> characters, CancellationToken ct = default, IOcrCtcCheckpoint? checkpoint = null)
    {
        if (steps is < 1 or > 40 || characters.Count is < 2 or > 32768 || probabilities.Length != checked(steps * characters.Count)) throw new ArgumentException("CTC shape.");
        Span<int> ids = stackalloc int[40]; Span<float> selected = stackalloc float[40];

        for (int t = 0; t < steps; t++)
        {
            checkpoint?.Step(t);
            ct.ThrowIfCancellationRequested(); int best = 0;
            var row = probabilities.Slice(t * characters.Count, characters.Count);
            for (int j = 0; j < row.Length; j++)
            {
                if (!float.IsFinite(row[j]) || row[j] < 0 || row[j] > 1) throw new InvalidDataException("Invalid neural CTC probability.");
                if (row[j] > row[best]) best = j;
            }
            ids[t] = best;
            selected[t] = row[best];
        }
        return Collapse(ids[..steps], selected[..steps], characters, ct);
    }

    internal static OcrRecResult Collapse(Span<int> ids, Span<float> selected,
        IReadOnlyList<string> characters, CancellationToken ct)
    {
        int count = 0, previous = -1;
        double sum = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            int best = ids[t];
            if (best != 0 && best != previous)
            {
                ids[count] = best;
                selected[count] = selected[t];
                sum += selected[count++];
            }
            previous = best;
        }
        StringBuilder text = new(count * 2);
        for (int i = 0; i < count; i++) { ct.ThrowIfCancellationRequested(); text.Append(characters[ids[i]]); }
        var result = OcrRecResult.Create(text.ToString(), count == 0 ? 0 : (float)(sum / count), ids[..count], selected[..count]);
        ct.ThrowIfCancellationRequested(); return result;
    }
}
internal interface IOcrCtcCheckpoint { void Step(int step); }

