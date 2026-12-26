using System.Globalization;
using System.Text.RegularExpressions;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

internal static class Clauses
{
    // Prefer intact text. Only inspect protected ranges when a split is necessary.
    private static readonly Regex Protected = new(
        @"https?://\S+|\{\{[^{}\r\n]+\}\}|\$?\{[^{}\r\n]+\}|%[sd]|" +
        @"[A-Z]+-\d+|(?:USD\s*|[$¥€])?[+-]?\d+(?:[,.:/-]\d+)*(?:" +
        @"\s*(?:%|％|公里|英里|千米|毫秒|秒|千克|公斤|元|岁|年|月|日|点|分|℃|" +
        @"(?:kilomet(?:er|re)s?|miles?)(?: per (?:hour|second))?\b|(?:ms|kg|km|m|s|GB|MB|°C)\b))?",
        RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));

    internal static IEnumerable<TokenBudget.Part> Translate(QingYiTranslator model, string text,
        string source, string target, int budget)
    {
        int Count(string span)
        {
            try { return model.CountInputTokens(span, source, target); }
            catch (EngineException error) when (error.Code == EngineError.InputLimitExceeded)
            {
                return int.MaxValue;
            }
        }

        IEnumerable<TokenBudget.Part> Visit(string span, int start, int tokens)
        {
            if (tokens <= budget)
            {
                var result = model.Run(span, source, target);
                if (result.SourceTokenCount != tokens) throw new InvalidDataException("Token count mismatch.");
                if (!result.ReachedTokenLimit && !string.IsNullOrWhiteSpace(result.Text))
                {
                    yield return new(start, span.Length, result);
                    yield break;
                }
            }

            var cuts = Boundaries(span).OrderBy(c => c.Rank).ThenBy(c => Math.Abs(c.Offset * 2 - span.Length));
            int cut = 0, left = 0, right = 0;
            foreach (var candidate in cuts)
            {
                int index = candidate.Offset;
                int first = Count(span[..index]);
                int second = Count(span[index..]);
                bool fits = first <= budget && second <= budget;
                // When more than two chunks are necessary, recurse from a balanced safe cut.
                if (fits || cut == 0 || Math.Abs(index * 2 - span.Length) < Math.Abs(cut * 2 - span.Length))
                    (cut, left, right) = (index, first, second);
                if (fits) break;
            }
            if (cut == 0) throw new InvalidDataException($"No safe split at offset {start}.");
            foreach (var part in Visit(span[..cut], start, left)) yield return part;
            foreach (var part in Visit(span[cut..], start + cut, right)) yield return part;
        }

        return Visit(text, 0, Count(text));
    }

    private static IEnumerable<(int Offset, int Rank)> Boundaries(string span)
    {
        var blocked = new bool[span.Length];
        foreach (Match match in Protected.Matches(span))
            Array.Fill(blocked, true, match.Index + 1, match.Length - 1);
        int depth = 0;
        foreach (int offset in StringInfo.ParseCombiningCharacters(span))
        {
            if (offset == 0) continue;
            char before = span[offset - 1];
            if ("(（[《".Contains(before)) depth++;
            if (")）]》".Contains(before)) depth = Math.Max(0, depth - 1);
            if (blocked[offset] || span.AsSpan(0, offset).IsWhiteSpace() || span.AsSpan(offset).IsWhiteSpace())
                continue;
            int rank = "。！？!?\n".Contains(before) || before == '.' && char.IsWhiteSpace(span[offset]) ? 0 :
                "；;".Contains(before) ? 1 :
                "，,：:—".Contains(before) ? 2 :
                "、".Contains(before) || char.IsWhiteSpace(before) ? 3 : 4;
            yield return (offset, rank + (depth > 0 ? 5 : 0));
        }
    }
}
