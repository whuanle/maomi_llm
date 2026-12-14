using System.Buffers;
using System.Globalization;
using System.Text;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal sealed class BertWordPieceTokenizer : IDisposable
{
    private readonly IReadOnlyList<GgufValue> _vocabulary;
    private int[]? _sorted;
    internal BertWordPieceTokenizer(IReadOnlyList<GgufValue> vocabulary, CancellationToken ct)
    {
        _vocabulary = vocabulary;
        int[] sorted = new int[vocabulary.Count];
        for (int i = 0; i < sorted.Length; i++) { if ((i & 255) == 0) ct.ThrowIfCancellationRequested(); sorted[i] = i; }
        Array.Sort(sorted, (a, b) => string.CompareOrdinal((string)vocabulary[a].Value, (string)vocabulary[b].Value));
        ct.ThrowIfCancellationRequested();
        for (int i = 1; i < sorted.Length; i++) if ((string)vocabulary[sorted[i - 1]].Value == (string)vocabulary[sorted[i]].Value) throw new EngineException(EngineError.InvalidModelSchema, "Duplicate WordPiece vocabulary token.", "tokenizer.ggml.tokens");
        _sorted = sorted;
    }
    internal int Encode(string input, Span<int> ids, bool rejectTruncation, out bool truncated, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (ids.Length < 256) throw new ArgumentException("Token destination requires 256 slots.");
        ValidateInput(input, ct);
        TokenWriter writer = new(ids); int normalizedBytes = 0;
        int segment = 0, index = 0;
        while (index < input.Length)
        {
            if ((index & 255) == 0) ct.ThrowIfCancellationRequested();
            int special = Special(input.AsSpan(index), out int chars);
            if (special >= 0)
            {
                Ordinary(input.AsSpan(segment, index - segment), ref writer, ref normalizedBytes, ct);
                normalizedBytes = checked(normalizedBytes + chars); CheckNormalized(normalizedBytes);
                writer.Add(special); index += chars; segment = index;
            }
            else index++;
        }
        Ordinary(input.AsSpan(segment), ref writer, ref normalizedBytes, ct);
        truncated = writer.Truncated;
        if (truncated && rejectTruncation) throw new EngineException(EngineError.InputLimitExceeded, "Input exceeds 254 content tokens.", "text");
        ct.ThrowIfCancellationRequested(); ids[writer.Count] = 102; return writer.Count + 1;
    }
    private void Ordinary(ReadOnlySpan<char> text, ref TokenWriter writer, ref int normalizedBytes, CancellationToken ct)
    {
        if (text.IsEmpty) return;
        if (Ascii.IsValid(text))
        {
            AsciiWords(text, ref writer, ref normalizedBytes, ct);
            return;
        }
        Span<char> chars = stackalloc char[2];
        StringBuilder clean = new(text.Length);
        for (int i = 0; i < text.Length;)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            Rune.DecodeFromUtf16(text[i..], out Rune rune, out int consumed); i += consumed;
            UnicodeCategory category = Rune.GetUnicodeCategory(rune);
            if (rune.Value is 0 or 0xfffd || category is UnicodeCategory.Control or UnicodeCategory.Format && rune.Value is not (9 or 10 or 13)) continue;
            if (Rune.IsWhiteSpace(rune)) { clean.Append(' '); continue; }
            if (Chinese(rune.Value)) clean.Append(' ');
            // Unicode full lowercase expands U+0130 into i+dot; the following accent
            // removal drops the dot. Rune simple lowercase alone does not do this.
            Rune lower = rune.Value == 0x130 ? new Rune('i') : Rune.ToLowerInvariant(rune);
            clean.Append(chars[..lower.EncodeToUtf16(chars)]);
            if (Chinese(rune.Value)) clean.Append(' ');
        }
        string decomposed = clean.ToString().Normalize(NormalizationForm.FormD);
        clean.Clear();
        foreach (Rune rune in decomposed.EnumerateRunes())
            if (Rune.GetUnicodeCategory(rune) != UnicodeCategory.NonSpacingMark)
                clean.Append(chars[..rune.EncodeToUtf16(chars)]);
        string value = clean.ToString();
        normalizedBytes = checked(normalizedBytes + Encoding.UTF8.GetByteCount(value)); CheckNormalized(normalizedBytes);
        int start = 0;
        for (int i = 0; i < value.Length;)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            Rune.DecodeFromUtf16(value.AsSpan(i), out Rune rune, out int consumed);
            if (Rune.IsWhiteSpace(rune) || Punctuation(rune))
            {
                if (i > start) Word(value.AsSpan(start, i - start), ref writer, ct);
                if (Punctuation(rune)) Word(value.AsSpan(i, consumed), ref writer, ct);
                start = i + consumed;
            }
            i += consumed;
        }
        if (start < value.Length) Word(value.AsSpan(start), ref writer, ct);
    }
    private void AsciiWords(ReadOnlySpan<char> text, ref TokenWriter writer, ref int normalizedBytes, CancellationToken ct)
    {
        // One extra character lets Word apply its normal >100 scalar [UNK] rule.
        // Dropped control characters join adjacent letters, unlike whitespace.
        Span<char> word = stackalloc char[101];
        int used = 0;
        for (int i = 0; i < text.Length; i++)
        {
            if ((i & 511) == 0) ct.ThrowIfCancellationRequested();
            char c = text[i];
            if (c is < ' ' and not ('\t' or '\n' or '\r') or '\x7f') continue;
            normalizedBytes++;
            if (char.IsAsciiLetterOrDigit(c))
            {
                if (used < word.Length) word[used++] = char.IsAsciiLetterUpper(c) ? (char)(c + 32) : c;
                continue;
            }
            if (used != 0) Word(word[..used], ref writer, ct);
            used = 0;
            if (c > ' ') Word(text.Slice(i, 1), ref writer, ct);
        }
        CheckNormalized(normalizedBytes);
        if (used != 0) Word(word[..used], ref writer, ct);
    }
    private void Word(scoped ReadOnlySpan<char> word, ref TokenWriter writer, CancellationToken ct)
    {
        if (writer.Truncated) return; // Entire text was still validated and normalized.
        Span<int> boundaries = stackalloc int[101]; int chars = 0;
        for (int i = 0; i < word.Length;)
        {
            if (chars == 100) { writer.Add(100); return; }
            boundaries[chars++] = i; Rune.DecodeFromUtf16(word[i..], out _, out int consumed); i += consumed;
        }
        boundaries[chars] = word.Length;
        Span<int> pieces = stackalloc int[100]; int count = 0;
        Span<char> candidate = stackalloc char[202];
        for (int begin = 0; begin < chars;)
        {
            ct.ThrowIfCancellationRequested(); int found = -1, end = chars;
            for (; end > begin; end--)
            {
                int prefix = begin == 0 ? 0 : 2;
                if (prefix != 0) { candidate[0] = '#'; candidate[1] = '#'; }
                var part = word.Slice(boundaries[begin], boundaries[end] - boundaries[begin]); part.CopyTo(candidate[prefix..]);
                found = Find(candidate[..(prefix + part.Length)]); if (found >= 0) break;
            }
            if (found < 0) { writer.Add(100); return; }
            pieces[count++] = found; begin = end;
        }
        foreach (int id in pieces[..count]) writer.Add(id);
    }
    private int Find(ReadOnlySpan<char> candidate)
    {
        var sorted = _sorted ?? throw new ObjectDisposedException(nameof(BertWordPieceTokenizer));
        int lo = 0, hi = sorted.Length - 1;
        while (lo <= hi) { int mid = lo + ((hi - lo) >> 1); int compare = candidate.SequenceCompareTo(((string)_vocabulary[sorted[mid]].Value).AsSpan()); if (compare == 0) return sorted[mid]; if (compare < 0) hi = mid - 1; else lo = mid + 1; }
        return -1;
    }
    internal static void ValidateInput(string value, CancellationToken ct)
    {
        int bytes = 0;
        for (int i = 0; i < value.Length;)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            if (Rune.DecodeFromUtf16(value.AsSpan(i), out var rune, out int consumed) != OperationStatus.Done) throw new ArgumentException("Input contains an invalid Unicode surrogate.", nameof(value));
            bytes = checked(bytes + rune.Utf8SequenceLength);
            if (bytes > 65536) throw new EngineException(EngineError.InputLimitExceeded, "Input exceeds 65536 UTF8 bytes.", "text");
            i += consumed;
        }
        ct.ThrowIfCancellationRequested();
    }
    private static void CheckNormalized(int bytes) { if (bytes > 262144) throw new EngineException(EngineError.InputLimitExceeded, "Normalized input exceeds 262144 UTF8 bytes.", "text"); }
    private static int Special(ReadOnlySpan<char> value, out int length)
    {
        length = 5;
        if (value.StartsWith("[PAD]", StringComparison.Ordinal)) return 0;
        if (value.StartsWith("[UNK]", StringComparison.Ordinal)) return 100;
        if (value.StartsWith("[CLS]", StringComparison.Ordinal)) return 101;
        if (value.StartsWith("[SEP]", StringComparison.Ordinal)) return 102;
        length = 6;
        if (value.StartsWith("[MASK]", StringComparison.Ordinal)) return 103;
        length = 0; return -1;
    }
    private static bool Chinese(int c) => c is >= 0x4e00 and <= 0x9fff or >= 0x3400 and <= 0x4dbf or >= 0x20000 and <= 0x2a6df or >= 0x2a700 and <= 0x2b73f or >= 0x2b740 and <= 0x2b81f or >= 0x2b820 and <= 0x2ceaf or >= 0xf900 and <= 0xfaff or >= 0x2f800 and <= 0x2fa1f;
    private static bool Punctuation(Rune rune) => rune.Value is >= 33 and <= 47 or >= 58 and <= 64 or >= 91 and <= 96 or >= 123 and <= 126 || Rune.GetUnicodeCategory(rune) is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation or UnicodeCategory.OpenPunctuation or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation or UnicodeCategory.FinalQuotePunctuation or UnicodeCategory.OtherPunctuation;
    public void Dispose() => _sorted = null;
    private ref struct TokenWriter
    {
        private readonly Span<int> _ids;
        internal int Count;
        internal bool Truncated;
        internal TokenWriter(Span<int> ids) { _ids = ids; ids[0] = 101; Count = 1; Truncated = false; }
        internal void Add(int id) { if (Count < 255) _ids[Count++] = id; else Truncated = true; }
    }
}
