using Maomi.LLM.Runtime.BM25;
using System.Text;

namespace Maomi.LLM.Runtime.Tests.BM25;

internal static class Bm25DictionaryTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("dictionary-primary-chinese-words-and-frequency-path", Words),
        new("dictionary-user-words-stopwords-and-query-integration", Business),
        new("dictionary-frequency-path-is-not-longest-match", Frequency),
        new("dictionary-known-subwords-and-unregistered-bigrams", Subwords),
        new("dictionary-mixed-terms-normalization-and-import", Import),
        new("dictionary-resource-validation-and-cancellation", Limits),
        new("dictionary-reduces-single-character-false-matches", Precision),
        new("dictionary-frequency-does-not-replace-bm25-corpus-statistics", Corpus),
        new("dictionary-snapshot-full-configuration-roundtrip", Roundtrip),
        new("dictionary-snapshot-fingerprint-limits-and-corruption", Corruption),
        new("dictionary-v1-source-fixture-retains-old-scores", Legacy),
        new("dictionary-custom-tokenizer-roundtrip-and-change-refusal", Custom),
        new("dictionary-custom-tokenizer-failure-preserves-source", CustomFailures),
    ];

    private static void Words(TestContext _)
    {
        var tokenizer = new Bm25ChineseTokenizer(options: new() { IncludeSubwords = false });
        AssertEx.True(tokenizer.Tokenize("南京市长江大桥").SequenceEqual(new[] { "南京市", "长江大桥" }));
        AssertEx.True(tokenizer.Tokenize("研究生命起源").SequenceEqual(new[] { "研究", "生命", "起源" }));
        AssertEx.True(tokenizer.Tokenize("请假审批").SequenceEqual(new[] { "请假", "审批" }));
        AssertEx.True(tokenizer.DictionaryEntryCount > 300_000);
        Console.WriteLine($"BM25 bundled dictionary: {tokenizer.DictionaryEntryCount} normalized terms; SHA-256={tokenizer.BuiltInDictionarySha256}");
    }

    private static void Business(TestContext _)
    {
        var tokenizer = new Bm25ChineseTokenizer(
            userWords: [new("猫咪智能推理平台")], stopWords: ["的", "了"]);
        AssertEx.True(tokenizer.Tokenize("猫咪智能推理平台的部署").Contains("猫咪智能推理平台"));
        AssertEx.True(!tokenizer.Tokenize("的了").Contains("的"));
        var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("manual", "猫咪智能推理平台的部署说明");
        AssertEx.Equal("manual", index.Search("猫咪智能推理平台")[0].DocumentId);
    }

    private static void Frequency(TestContext _)
    {
        var options = new Bm25ChineseTokenizerOptions { UseBuiltInDictionary = false, IncludeSubwords = false, IncludeUnknownBigrams = false };
        var split = new Bm25ChineseTokenizer([new("甲", 100), new("乙", 100), new("甲乙", 1)], options: options);
        AssertEx.True(split.Tokenize("甲乙").SequenceEqual(new[] { "甲", "乙" }));
        var joined = new Bm25ChineseTokenizer([new("甲", 100), new("乙", 100), new("甲乙", 10000)], options: options);
        AssertEx.True(joined.Tokenize("甲乙").SequenceEqual(new[] { "甲乙" }));
    }

    private static void Subwords(TestContext _)
    {
        var options = new Bm25ChineseTokenizerOptions { UseBuiltInDictionary = false };
        var tokenizer = new Bm25ChineseTokenizer([new("猫咪平台"), new("猫咪", 1), new("平台", 1)], options: options);
        var terms = tokenizer.Tokenize("猫咪平台");
        AssertEx.True(terms.Contains("猫咪平台") && terms.Contains("猫咪") && terms.Contains("平台"));
        var unknown = new Bm25ChineseTokenizer(options: options);
        AssertEx.True(unknown.Tokenize("\U00020000\U00020001").Contains("\U00020000\U00020001"));
        AssertEx.True(!unknown.Tokenize("甲，乙").Contains("甲乙"));
        AssertEx.True(!unknown.Tokenize("甲 乙").Contains("甲乙"));
    }

    private static void Import(TestContext _)
    {
        using var reader = new StringReader("\uFEFF# business terms\r\n猫咪平台 20000 nz\nMaomi平台\nGPT-4o 30000\n");
        var tokenizer = Bm25ChineseTokenizer.FromUserDictionary(reader, stopWords: ["的"]);
        AssertEx.Equal(-1, reader.Peek()); AssertEx.Equal(3, tokenizer.UserWords.Count);
        AssertEx.True(tokenizer.Tokenize("Ｍａｏｍｉ平台的GPT-4o").Contains("maomi平台"));
        AssertEx.True(tokenizer.Tokenize("GPT-4o").Contains("gpt-4o"));
        AssertEx.True(tokenizer.Tokenize("B超检查 C# AT&T").Contains("b超"));
        var same = new Bm25ChineseTokenizer([new("GPT-4o", 30000), new("Maomi平台"), new("猫咪平台", 20000)], ["的"]);
        AssertEx.Equal(tokenizer.ConfigurationId, same.ConfigurationId);
        AssertEx.True(tokenizer.Tokenize("Cafe\u0301 API").Contains("café"));
        AssertEx.Throws<ArgumentException>(() => tokenizer.Tokenize("ok\ud800"));
    }

    private static void Limits(TestContext _)
    {
        foreach (Bm25Word[] words in new Bm25Word[][]
        {
            [new("", 1)], [new("two words", 1)], [new("a", 0)], [new("bad\ud800", 1)],
            [new(new string('x', 65), 1)], [new("Ａ", 1), new("a", 2)]
        }) AssertEx.Throws<ArgumentException>(() => new Bm25ChineseTokenizer(words));
        AssertEx.Throws<EngineException>(() => new Bm25ChineseTokenizer(Enumerable.Range(0, 10001).Select(i => new Bm25Word("word" + i))));
        using var malformed = new StringReader("word not-a-number");
        AssertEx.Throws<InvalidDataException>(() => Bm25ChineseTokenizer.FromUserDictionary(malformed));
        using var largeLine = new StringReader(new string('a', 1025));
        AssertEx.Throws<EngineException>(() => Bm25ChineseTokenizer.FromUserDictionary(largeLine));
        using var emptyLines = new StringReader(new string('\n', 1_000_001));
        AssertEx.Throws<EngineException>(() => Bm25ChineseTokenizer.FromUserDictionary(emptyLines));
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        using var source = new StringReader("term");
        AssertEx.Throws<OperationCanceledException>(() => Bm25ChineseTokenizer.FromUserDictionary(source, cancellationToken: cancelled.Token));
        AssertEx.Throws<OperationCanceledException>(() => Bm25ChineseTokenizer.Default.Tokenize("请假", cancelled.Token));
    }

    private static void Precision(TestContext _)
    {
        var index = new Bm25Index(); var rule = new Bm25Index(tokenizer: new Bm25RuleTokenizer());
        Bm25Document[] sources = [new("approval", "请假审批流程"), new("audit", "财务审计流程")];
        index.AddDocuments(sources); rule.AddDocuments(sources);
        AssertEx.Equal(1, index.Search("审批").Count);
        AssertEx.Equal("approval", index.Search("审批")[0].DocumentId);
        AssertEx.Equal(2, rule.Search("审批").Count);
    }

    private static void Corpus(TestContext _)
    {
        // If segmentation is identical, dictionary frequencies must not enter BM25 scores.
        var low = new Bm25Index(tokenizer: new Bm25ChineseTokenizer([new("alpha", 1)]));
        var high = new Bm25Index(tokenizer: new Bm25ChineseTokenizer([new("alpha", 1_000_000)]));
        Bm25Document[] docs = [new("1", "alpha alpha beta"), new("2", "beta gamma")];
        low.AddDocuments(docs); high.AddDocuments(docs);
        AssertEx.True(low.Search("alpha beta").SequenceEqual(high.Search("alpha beta")));
    }

    private static void Roundtrip(TestContext _)
    {
        foreach (bool useBuiltIn in new[] { true, false })
        {
            var tokenizer = new Bm25ChineseTokenizer([new("猫咪推理平台", 12345)], ["的", "了"], new()
            { UseBuiltInDictionary = useBuiltIn, IncludeSubwords = false, IncludeUnknownBigrams = false });
            var index = new Bm25Index(tokenizer: tokenizer);
            index.AddText("manual", "猫咪推理平台的部署说明");
            using var stream = new MemoryStream(); index.Save(stream); stream.Position = 0;
            var loaded = Bm25Index.Load(stream);
            AssertEx.Equal(tokenizer.ConfigurationId, loaded.TokenizerConfigurationId);
            AssertEx.True(index.Search("猫咪推理平台").SequenceEqual(loaded.Search("猫咪推理平台")));
            using var saved = new MemoryStream(); loaded.Save(saved);
            AssertEx.True(stream.ToArray().SequenceEqual(saved.ToArray()));
        }
    }

    private static void Corruption(TestContext _)
    {
        var index = new Bm25Index(tokenizer: new Bm25ChineseTokenizer([new("猫咪平台", 2)]));
        index.AddText("doc", "猫咪平台");
        using var stream = new MemoryStream(); index.Save(stream); byte[] original = stream.ToArray();
        int flag = 44 + BitConverter.ToInt32(original, 40);
        int hashLength = flag + 3;
        int hash = hashLength + 4;
        int userCount = hash + BitConverter.ToInt32(original, hashLength);
        int word = userCount + 4;
        int frequency = word + 4 + BitConverter.ToInt32(original, word);
        foreach (int offset in new[] { 44, flag, hash })
        {
            byte[] bad = (byte[])original.Clone(); bad[offset] = (byte)'!';
            AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(bad)));
        }
        byte[] excess = (byte[])original.Clone(); BitConverter.GetBytes(int.MaxValue).CopyTo(excess, userCount);
        AssertEx.Throws<EngineException>(() => Bm25Index.Load(new MemoryStream(excess)));
        byte[] invalidFrequency = (byte[])original.Clone(); BitConverter.GetBytes(0).CopyTo(invalidFrequency, frequency);
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(invalidFrequency)));
        foreach (int length in new[] { flag, hash, userCount, frequency + 1 })
            AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(original[..length])));
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(original), tokenizer: new Bm25RuleTokenizer()));
    }

    private static void Legacy(TestContext _)
    {
        // Independent wire fixture, not produced through the current Runtime snapshot writer.
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write("MAOMIBM1"u8); writer.Write(1); writer.Write(1);
            writer.Write(1.2); writer.Write(.75); writer.Write(1000); writer.Write(100); writer.Write(1);
            writer.Write(3); writer.Write("old"u8); writer.Write(false);
            byte[] text = Encoding.UTF8.GetBytes("请假审批"); writer.Write(text.Length); writer.Write(text);
        }
        stream.Position = 0;
        var old = Bm25Index.Load(stream);
        AssertEx.Equal("maomi-rule-v1", old.TokenizerConfigurationId);
        // v1 single-character matching finds 审 even when query bigram 审计 is absent.
        AssertEx.Equal("old", old.Search("审计")[0].DocumentId);
        var fresh = new Bm25Index(tokenizer: new Bm25RuleTokenizer()); fresh.AddText("old", "请假审批");
        AssertEx.True(old.Search("审计").SequenceEqual(fresh.Search("审计")));
        using var v2 = new MemoryStream(); old.Save(v2); v2.Position = 0;
        AssertEx.True(Bm25Index.Load(v2).Search("审计").SequenceEqual(old.Search("审计")));
    }

    private sealed class CustomTokenizer : IBm25Tokenizer
    {
        public string ConfigurationId { get; set; } = "test-whitespace-v1";
        public bool Fail { get; set; }
        public IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default) =>
            Fail ? [""] : text.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries);
    }

    private static void Custom(TestContext _)
    {
        var tokenizer = new CustomTokenizer(); var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("a", "ALPHA beta");
        using var stream = new MemoryStream(); index.Save(stream); byte[] bytes = stream.ToArray();
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(bytes)));
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(bytes), tokenizer: new CustomTokenizer { ConfigurationId = "different" }));
        var loaded = Bm25Index.Load(new MemoryStream(bytes), tokenizer: new CustomTokenizer());
        AssertEx.True(index.Search("alpha").SequenceEqual(loaded.Search("alpha")));
        tokenizer.ConfigurationId = "changed";
        AssertEx.Throws<InvalidOperationException>(() => index.Search("alpha"));
        AssertEx.Throws<InvalidOperationException>(() => index.AddText("empty", ""));
        using var target = new MemoryStream();
        AssertEx.Throws<InvalidOperationException>(() => index.Save(target)); AssertEx.Equal(0L, target.Length);
    }

    private static void CustomFailures(TestContext _)
    {
        var tokenizer = new CustomTokenizer(); var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("a", "old"); tokenizer.Fail = true;
        AssertEx.Throws<ArgumentException>(() => index.AddText("a", "replacement"));
        tokenizer.Fail = false;
        AssertEx.Equal("old", index.Search("old")[0].Text);
    }
}
