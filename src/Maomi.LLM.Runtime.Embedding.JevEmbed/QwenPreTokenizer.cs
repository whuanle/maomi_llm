using System.Text;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal static class QwenPreTokenizer
{
    // Implements the seven ordered alternatives of the audited Qwen expression over Unicode scalars.
    internal static int PieceEnd(ReadOnlySpan<Rune> text, int start, UnicodeCategories categories)
    {
        int n = text.Length, c = text[start].Value;
        if (c == '\'' && start + 1 < n)
        {
            int next = AsciiLower(text[start + 1].Value);
            if (next is 's' or 't' or 'm' or 'd') return start + 2;
            if (start + 2 < n && ((next == 'r' && AsciiLower(text[start + 2].Value) == 'e') ||
                (next == 'v' && AsciiLower(text[start + 2].Value) == 'e') || (next == 'l' && AsciiLower(text[start + 2].Value) == 'l'))) return start + 3;
        }
        int i = start;
        if (!categories.Letter(c) && !categories.Number(c) && c is not ('\r' or '\n')) i++;
        if (i < n && categories.Letter(text[i].Value))
        { do { i++; } while (i < n && categories.Letter(text[i].Value)); return i; }
        if (categories.Number(c)) return start + 1;
        i = c == ' ' ? start + 1 : start;
        if (i < n && Symbol(text[i].Value, categories))
        {
            do { i++; } while (i < n && Symbol(text[i].Value, categories));
            while (i < n && text[i].Value is '\r' or '\n') i++;
            return i;
        }
        i = start; int lastNewline = -1;
        while (i < n && UnicodeCategories.White(text[i].Value)) { if (text[i].Value is '\r' or '\n') lastNewline = i; i++; }
        if (lastNewline >= start) return lastNewline + 1;
        if (i == n) return i;
        if (i - start >= 2) return i - 1;
        if (i > start) return i;
        throw new InvalidOperationException("Qwen pretokenizer did not cover a Unicode scalar.");
    }
    private static bool Symbol(int c, UnicodeCategories categories) => !UnicodeCategories.White(c) && !categories.Letter(c) && !categories.Number(c);
    private static int AsciiLower(int c) => c is >= 'A' and <= 'Z' ? c + 32 : c;
    internal static string[] Split(string text, UnicodeCategories categories)
    {
        Rune[] runes = text.EnumerateRunes().ToArray(); List<string> pieces = [];
        for (int i = 0; i < runes.Length;) { int end = PieceEnd(runes, i, categories); StringBuilder b = new(); for (int j = i; j < end; j++) b.Append(runes[j].ToString()); pieces.Add(b.ToString()); i = end; }
        return pieces.ToArray();
    }
}
