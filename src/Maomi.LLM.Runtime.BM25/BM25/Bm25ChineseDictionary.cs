using System.Collections.Frozen;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

internal sealed class Bm25ChineseDictionary
{
    internal const string Sha256 = "7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8";
    internal static Lazy<Bm25ChineseDictionary> BuiltIn { get; } = new(Load);
    internal FrozenDictionary<string, int> Words { get; }
    internal long TotalFrequency { get; }
    internal int MaxWordChars { get; }

    private Bm25ChineseDictionary(Dictionary<string, int> words)
    {
        Words = words.ToFrozenDictionary(StringComparer.Ordinal);
        TotalFrequency = words.Values.Sum(x => (long)x);
        MaxWordChars = words.Keys.Max(x => x.Length);
    }

    private static Bm25ChineseDictionary Load()
    {
        using Stream stream = typeof(Bm25ChineseDictionary).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.BM25.jieba-dict.txt")
            ?? throw new InvalidDataException("Bundled BM25 Chinese dictionary is missing.");
        if (Convert.ToHexStringLower(SHA256.HashData(stream)) != Sha256)
            throw new InvalidDataException("Bundled BM25 Chinese dictionary fingerprint mismatch.");
        stream.Position = 0;
        using var reader = new StreamReader(stream, new UTF8Encoding(false, true));
        var words = new Dictionary<string, int>(350_000, StringComparer.Ordinal);
        int lines = 0;
        while (reader.ReadLine() is string line)
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (fields.Length is < 2 or > 3 || !int.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out int frequency) || frequency <= 0)
                throw new InvalidDataException("Invalid bundled BM25 dictionary record.");
            string word = fields[0].Normalize(NormalizationForm.FormKC).ToLowerInvariant();
            if (word.Length is < 1 or > 64) throw new InvalidDataException("Invalid bundled BM25 dictionary word length.");
            words[word] = checked(words.GetValueOrDefault(word) + frequency);
            lines++;
        }
        if (lines != 349_046) throw new InvalidDataException("Incomplete bundled BM25 dictionary.");
        return new(words);
    }
}
