using System.Globalization;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

internal static class Bm25Tokenizer
{
    internal const int Version = 1;

    internal static Dictionary<string, int> Frequencies(string text, CancellationToken ct)
    {
        // Normalize validates the entire UTF-16 input, including text after a chunk/query boundary.
        string normalized = text.Normalize(NormalizationForm.FormKC).ToLowerInvariant();
        var terms = new Dictionary<string, int>(StringComparer.Ordinal);
        var word = new StringBuilder();
        string? previousCjk = null;
        int position = 0;
        foreach (Rune rune in normalized.EnumerateRunes())
        {
            if ((position++ & 255) == 0) ct.ThrowIfCancellationRequested();
            if (IsCjk(rune.Value))
            {
                Flush();
                string current = rune.ToString();
                Add(current);
                if (previousCjk is not null) Add(previousCjk + current);
                previousCjk = current;
            }
            else
            {
                previousCjk = null;
                UnicodeCategory category = Rune.GetUnicodeCategory(rune);
                if (Rune.IsLetterOrDigit(rune) || (word.Length > 0 && category is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark))
                    word.Append(rune.ToString());
                else Flush();
            }
        }
        Flush();
        return terms;

        void Add(string term) => terms[term] = terms.GetValueOrDefault(term) + 1;
        void Flush()
        {
            if (word.Length == 0) return;
            Add(word.ToString());
            word.Clear();
        }
    }

    private static bool IsCjk(int value) => value is
        >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or
        >= 0xF900 and <= 0xFAFF or >= 0x20000 and <= 0x323AF or
        >= 0x3040 and <= 0x30FF or >= 0xAC00 and <= 0xD7AF;
}
