#if TOKEN_BUDGET
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

// A sentence or subtitle keeps its caller-supplied ID. Split long spans only at text
// element boundaries. The two offsets cover the original input including whitespace.
internal static class TokenBudget
{
    internal sealed record Part(int Start, int Length, QingYiTranslationResult Translation);

    internal static IEnumerable<Part> Translate(QingYiTranslator model, string text, string source,
        string target, int maxSourceTokens, CancellationToken cancellationToken)
    {
        if (maxSourceTokens is < 3 or > 512) throw new ArgumentOutOfRangeException(nameof(maxSourceTokens));
        int[] starts = StringInfo.ParseCombiningCharacters(text);
        return Visit(0, starts.Length);

        int Offset(int index) => index == starts.Length ? text.Length : starts[index];

        IEnumerable<Part> Visit(int begin, int end)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int start = Offset(begin);
            int length = Offset(end) - start;
            string span = text.Substring(start, length);
            int tokens;
            try { tokens = model.CountInputTokens(span, source, target, cancellationToken); }
            catch (EngineException error) when (error.Code == EngineError.InputLimitExceeded) { tokens = int.MaxValue; }
            if (tokens <= maxSourceTokens)
            {
                var result = model.Run(span, source, target, cancellationToken: cancellationToken);
                if (result.SourceTokenCount != tokens) throw new InvalidDataException("Tokenizer mismatch.");
                if (!result.ReachedTokenLimit && !string.IsNullOrWhiteSpace(result.Text))
                {
                    yield return new(start, length, result);
                    yield break;
                }
            }

            // Retry smaller spans on output truncation. Never publish a partial translation.
            int middle = begin + (end - begin) / 2;
            int split = -1;
            int firstContent = span.Length - span.AsSpan().TrimStart().Length;
            int lastContentEnd = span.AsSpan().TrimEnd().Length;
            int best = int.MaxValue;
            for (int i = begin + 1; i < end; i++)
            {
                int cut = Offset(i) - start;
                if (cut <= firstContent || cut >= lastContentEnd) continue;
                char previous = span[cut - 1];
                int preference = "。！？!?\n".Contains(previous) ? 0 :
                    char.IsWhiteSpace(previous) || "，,、；;".Contains(previous) ? 1 : 2;
                int score = Math.Abs(i - middle) + preference * Math.Max(1, (end - begin) / 6);
                if (score >= best) continue;
                best = score;
                split = i;
            }
            if (split < 0) throw new InvalidDataException($"Cannot translate the source at offset {start}.");
            foreach (var part in Visit(begin, split)) yield return part;
            foreach (var part in Visit(split, end)) yield return part;
        }
    }
}
#endif
