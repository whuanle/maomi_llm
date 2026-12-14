namespace Maomi.LLM.Runtime.BM25;

public sealed partial class Bm25Index
{
    private static void WriteMultilingual(BinaryWriter writer, Bm25MultilingualTokenizer tokenizer, CancellationToken ct)
    {
        writer.Write(tokenizer.Options.StemEnglish);
        writer.Write(tokenizer.Options.SplitIdentifiers);
        writer.Write(tokenizer.Options.UseBuiltInTechnicalTerms);
        writer.Write(tokenizer.Options.Chinese.UseBuiltInDictionary);
        writer.Write(tokenizer.Options.Chinese.IncludeSubwords);
        writer.Write(tokenizer.Options.Chinese.IncludeUnknownBigrams);
        WriteString(writer, tokenizer.ChineseTokenizer.BuiltInDictionarySha256 ?? "", ct);
        WriteString(writer, tokenizer.BuiltInTechnicalTermsSha256 ?? "", ct);
        writer.Write(tokenizer.UserWords.Count);
        foreach (Bm25Word word in tokenizer.UserWords) { WriteString(writer, word.Text, ct); writer.Write(word.Frequency); }
        writer.Write(tokenizer.StopWords.Count);
        foreach (string stop in tokenizer.StopWords) WriteString(writer, stop, ct);
        writer.Write(tokenizer.Terms.Count);
        foreach (Bm25Term term in tokenizer.Terms)
        {
            WriteString(writer, term.Canonical, ct); writer.Write(term.Aliases.Count);
            foreach (string alias in term.Aliases) WriteString(writer, alias, ct);
        }
    }

    private static IBm25Tokenizer ReadMultilingual(BinaryReader reader, string expectedId, IBm25Tokenizer? external, CancellationToken ct)
    {
        var options = new Bm25MultilingualTokenizerOptions
        {
            StemEnglish = ReadFlag(reader), SplitIdentifiers = ReadFlag(reader), UseBuiltInTechnicalTerms = ReadFlag(reader),
            Chinese = new()
            {
                UseBuiltInDictionary = ReadFlag(reader), IncludeSubwords = ReadFlag(reader), IncludeUnknownBigrams = ReadFlag(reader)
            }
        };
        string chineseHash = ReadString(reader, 64, ct), technicalHash = ReadString(reader, 64, ct);
        if (chineseHash != (options.Chinese.UseBuiltInDictionary ? Bm25ChineseDictionary.Sha256 : "") ||
            technicalHash != (options.UseBuiltInTechnicalTerms ? Bm25MultilingualTokenizer.Default.BuiltInTechnicalTermsSha256 : ""))
            throw new InvalidDataException("Multilingual dictionary/glossary fingerprint mismatch.");
        int wordCount = ReadTermCount(reader);
        var words = new List<Bm25Word>();
        for (int i = 0; i < wordCount; i++) words.Add(new(ReadString(reader, 64, ct), reader.ReadInt32()));
        int stopCount = ReadTermCount(reader);
        var stops = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < stopCount; i++)
            if (!stops.Add(ReadString(reader, 64, ct))) throw new InvalidDataException("Duplicate multilingual stopword.");
        int termCount = ReadTermCount(reader);
        var terms = new List<Bm25Term>();
        int aliasCount = 0, chars = 0;
        for (int i = 0; i < termCount; i++)
        {
            string canonical = ReadString(reader, 64, ct);
            int count = reader.ReadInt32();
            if (count < 0) throw new InvalidDataException("Negative term alias count.");
            Limit(count > 32 || (long)aliasCount + count + 1 > Bm25TermMatcher.MaxAliases, "Term alias count limit exceeded.");
            aliasCount += count + 1; chars += canonical.Length;
            var aliases = new List<string>();
            var seen = new HashSet<string>(StringComparer.Ordinal);
            for (int j = 0; j < count; j++)
            {
                string alias = ReadString(reader, 128, ct); chars += alias.Length;
                Limit(chars > 1_000_000, "Term alias character limit exceeded.");
                if (!seen.Add(alias)) throw new InvalidDataException("Duplicate term alias.");
                aliases.Add(alias);
            }
            terms.Add(new(canonical, aliases.ToArray()));
        }
        Bm25MultilingualTokenizer restored;
        try { restored = new(words, terms, stops, options); }
        catch (ArgumentException e) { throw new InvalidDataException("Invalid multilingual tokenizer configuration.", e); }
        if (restored.ConfigurationId != expectedId || (external is not null && external.ConfigurationId != expectedId))
            throw new InvalidDataException("Multilingual tokenizer configuration fingerprint mismatch.");
        return restored;
    }
}
