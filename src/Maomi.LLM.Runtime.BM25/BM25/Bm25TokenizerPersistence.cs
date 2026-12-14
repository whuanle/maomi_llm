namespace Maomi.LLM.Runtime.BM25;

public sealed partial class Bm25Index
{
    private void WriteTokenizer(BinaryWriter writer, CancellationToken ct)
    {
        if (_tokenizer is Bm25RuleTokenizer) return;
        WriteString(writer, TokenizerConfigurationId, ct);
        if (_tokenizer is Bm25MultilingualTokenizer multilingual) { WriteMultilingual(writer, multilingual, ct); return; }
        if (_tokenizer is not Bm25ChineseTokenizer chinese) return;
        writer.Write(chinese.Options.UseBuiltInDictionary);
        writer.Write(chinese.Options.IncludeSubwords);
        writer.Write(chinese.Options.IncludeUnknownBigrams);
        WriteString(writer, chinese.BuiltInDictionarySha256 ?? "", ct);
        writer.Write(chinese.UserWords.Count);
        foreach (Bm25Word word in chinese.UserWords)
        {
            WriteString(writer, word.Text, ct); writer.Write(word.Frequency);
        }
        writer.Write(chinese.StopWords.Count);
        foreach (string stop in chinese.StopWords) WriteString(writer, stop, ct);
    }

    private static IBm25Tokenizer ReadTokenizer(BinaryReader reader, int kind, IBm25Tokenizer? external, CancellationToken ct)
    {
        if (kind == 1)
        {
            var legacy = new Bm25RuleTokenizer();
            if (external is not null && external.ConfigurationId != legacy.ConfigurationId)
                throw new InvalidDataException("Supplied tokenizer does not match the rule-based snapshot.");
            return legacy;
        }
        string expectedId = ReadString(reader, 256, ct);
        if (string.IsNullOrWhiteSpace(expectedId)) throw new InvalidDataException("Empty tokenizer configuration ID.");
        if (kind == 4) return ReadMultilingual(reader, expectedId, external, ct);
        if (kind == 3)
        {
            if (external is null || external.ConfigurationId != expectedId)
                throw new InvalidDataException("This snapshot requires its matching custom tokenizer.");
            return external;
        }
        var options = new Bm25ChineseTokenizerOptions
        {
            UseBuiltInDictionary = ReadFlag(reader),
            IncludeSubwords = ReadFlag(reader),
            IncludeUnknownBigrams = ReadFlag(reader)
        };
        string dictionaryHash = ReadString(reader, 64, ct);
        if (dictionaryHash != (options.UseBuiltInDictionary ? Bm25ChineseDictionary.Sha256 : ""))
            throw new InvalidDataException("Bundled BM25 dictionary version mismatch.");
        int count = ReadTermCount(reader);
        var words = new List<Bm25Word>();
        for (int i = 0; i < count; i++) words.Add(new(ReadString(reader, 64, ct), reader.ReadInt32()));
        int stopCount = ReadTermCount(reader);
        var stops = new List<string>();
        var seenStops = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < stopCount; i++)
        {
            string stop = ReadString(reader, 64, ct);
            if (!seenStops.Add(stop)) throw new InvalidDataException("Duplicate BM25 stopword.");
            stops.Add(stop);
        }
        Bm25ChineseTokenizer restored;
        try { restored = new(words, stops, options); }
        catch (ArgumentException e) { throw new InvalidDataException("Invalid BM25 tokenizer configuration.", e); }
        if (restored.ConfigurationId != expectedId || (external is not null && external.ConfigurationId != expectedId))
            throw new InvalidDataException("BM25 tokenizer configuration fingerprint mismatch.");
        return restored;
    }

    private static bool ReadFlag(BinaryReader reader) => reader.ReadByte() switch
    {
        0 => false, 1 => true, _ => throw new InvalidDataException("Invalid tokenizer flag.")
    };

    private static int ReadTermCount(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("Negative tokenizer term count.");
        Limit(count > Bm25ChineseTokenizer.MaxUserWords, "Tokenizer term count limit exceeded.");
        return count;
    }
}
