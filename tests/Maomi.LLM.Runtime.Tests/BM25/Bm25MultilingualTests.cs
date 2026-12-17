using Maomi.LLM.Runtime.BM25;
using System.Text;

namespace Maomi.LLM.Runtime.Tests.BM25;

internal static class Bm25MultilingualTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("multilingual-english-inflections-retrieve", English),
        new("multilingual-professional-symbols-remain-distinct", Technical),
        new("multilingual-explicit-domain-aliases-and-mixed-script", Terms),
        new("multilingual-independent-porter-vectors", Porter),
        new("multilingual-english-possessives-irregulars-and-identifiers", EnglishBoundaries),
        new("multilingual-software-ai-ops-data-aliases", BuiltIns),
        new("multilingual-word-boundaries-and-longest-phrase", AliasBoundaries),
        new("multilingual-options-and-stopwords", Options),
        new("multilingual-terms-immutable-normalized-and-validated", Validation),
        new("multilingual-term-dictionary-reader-and-cancellation", Import),
        new("multilingual-v3-roundtrip-source-offsets-and-options", Roundtrip),
        new("multilingual-v2-profile-remains-unchanged", Legacy),
        new("multilingual-v3-metadata-corruption-refused", Corruption),
    ];

    private static void English(TestContext _)
    {
        var index = new Bm25Index();
        index.AddText("manual", "The servers are running database queries.");
        AssertEx.Equal("manual", index.Search("server run query")[0].DocumentId);
        var tokenizer = new Bm25MultilingualTokenizer();
        AssertEx.True(tokenizer.Tokenize("servers running queries").Contains("@stem:run"));
    }

    private static void Technical(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer();
        var words = tokenizer.Tokenize("C++ C# .NET HTTP/2 GPT-4o OAuth2认证 Node.js");
        foreach (string word in new[] { "c++", "c#", ".net", "http/2", "gpt-4o", "oauth2", "node.js", "认证" })
            AssertEx.True(words.Contains(word), $"Missing technical token: {word}");
        var index = new Bm25Index(); index.AddText("cpp", "C++"); index.AddText("cs", "C#");
        AssertEx.Equal(1, index.Search("C++").Count); AssertEx.Equal(1, index.Search("C#").Count);
        AssertEx.True(index.Search("C++").All(x => x.DocumentId == "cpp"));
        AssertEx.True(index.Search("C#").All(x => x.DocumentId == "cs"));
    }

    private static void Terms(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer(terms:
            [new("acute myocardial infarction", "急性心肌梗死", "AMI"), new("maomi inference", "猫咪推理引擎", "MaomiInference")]);
        var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("medical", "Acute myocardial infarction treatment protocol.");
        index.AddText("software", "MaomiInference 支持 Kubernetes部署与 OAuth2认证。");
        AssertEx.Equal("medical", index.Search("急性心肌梗死")[0].DocumentId);
        AssertEx.Equal("software", index.Search("猫咪推理引擎 K8s")[0].DocumentId);
    }

    private static void Porter(TestContext _)
    {
        // Independent Porter vocabulary/output samples, snowball-data revision
        // 019921c3a41c2b70063ee3feb215a00c8e594597, porter/{voc,output}.txt.
        (string Word, string Expected)[] vectors =
        [
            ("caresses", "caress"), ("ponies", "poni"), ("ties", "ti"), ("agreed", "agre"),
            ("plastered", "plaster"), ("sing", "sing"), ("troubled", "troubl"), ("sized", "size"),
            ("hopping", "hop"), ("falling", "fall"), ("hissing", "hiss"), ("failing", "fail"),
            ("filing", "file"), ("happy", "happi"), ("sky", "sky"), ("conditional", "condit"),
            ("rational", "ration"), ("electricity", "electr"), ("hopeful", "hope"), ("goodness", "good"),
            ("revival", "reviv"), ("allowance", "allow"), ("inference", "infer"), ("defensible", "defens"),
            ("adoption", "adopt"), ("communism", "commun"), ("effective", "effect"), ("rate", "rate"),
            ("cease", "ceas"), ("controll", "control"), ("roll", "roll"), ("running", "run"), ("queries", "queri"),
            ("as", "a"), ("ay", "ai"), ("is", "i"), ("s", "")
        ];
        foreach (var (word, expected) in vectors) AssertEx.Equal(expected, Bm25EnglishStemmer.Stem(word), word);
    }

    private static void EnglishBoundaries(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer();
        var words = tokenizer.Tokenize("Server’s GetHTTPResponse client_id Node.js OAuth2认证");
        foreach (string token in new[] { "server", "get", "http", "response", "client", "id", "node.js", "oauth2", "认证" })
            AssertEx.True(words.Contains(token), token);
        AssertEx.True(!words.Contains("@stem:redi"));
        AssertEx.True(tokenizer.Tokenize("Redis Kubernetes Windows").All(x => !x.StartsWith("@stem:", StringComparison.Ordinal)));
        var index = new Bm25Index(); index.AddText("vectors", "indices matrices children");
        foreach (string query in new[] { "index", "matrix", "child" }) AssertEx.Equal("vectors", index.Search(query)[0].DocumentId);
    }

    private static void BuiltIns(TestContext _)
    {
        AssertEx.Equal("db895c2b27ee439da657fd35f6f90f7d38709eeca08a0f2b69909017ec5cd5e9",
            Bm25MultilingualTokenizer.Default.BuiltInTechnicalTermsSha256!);
        (string Text, string Query)[] cases =
        [
            ("Kubernetes deployment.", "K8s"), ("OpenTelemetry collects traces.", "OTel"),
            ("A large language model.", "大语言模型"), ("RAG.", "检索增强生成"),
            ("Data warehouse ingestion.", "数仓"), ("A vector database.", "向量库"),
            ("Redis's configuration.", "Redis"), ("Embedding models.", "嵌入模型"),
            ("Kafka 消费组", "Apache Kafka"), ("Kubernetes's deployment", "K8s")
        ];
        foreach (var (text, query) in cases)
        { var index = new Bm25Index(); index.AddText("doc", text); AssertEx.Equal("doc", index.Search(query)[0].DocumentId, text + " / " + query); }
    }

    private static void AliasBoundaries(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer();
        AssertEx.True(!tokenizer.Tokenize("mail OpenAI myk8scluster").Contains("@term:ai"));
        AssertEx.True(!tokenizer.Tokenize("myk8scluster").Contains("@term:kubernetes"));
        AssertEx.True(tokenizer.Tokenize("AI认证 K8s部署").Contains("@term:ai"));
        var matcher = new Bm25TermMatcher([new("large language model", "llm"), new("language model")]);
        var matches = new List<string>(); matcher.AddMatches("large language model.", matches.Add, default);
        AssertEx.True(matches.SequenceEqual(new[] { "@term:large language model" }));
        var words = tokenizer.Tokenize("K8s Kubernetes Kubernetes");
        AssertEx.Equal(1, words.Count(x => x == "@term:kubernetes"));
    }

    private static void Options(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer(stopWords: ["the", "的", "RAG"], options: new()
        { StemEnglish = false, SplitIdentifiers = false, UseBuiltInTechnicalTerms = false });
        var words = tokenizer.Tokenize("the running client_id 的 RAG");
        AssertEx.True(words.Contains("running") && words.Contains("client_id"));
        AssertEx.True(!words.Contains("the") && !words.Contains("的") && !words.Contains("rag"));
        AssertEx.True(!words.Any(x => x.StartsWith("@stem:", StringComparison.Ordinal) || x.StartsWith("@term:", StringComparison.Ordinal)));
        var stop = new Bm25MultilingualTokenizer(stopWords: ["rag"]);
        AssertEx.True(!stop.Tokenize("RAG").Contains("@term:rag"));
    }

    private static void Validation(TestContext _)
    {
        string[] aliases = ["MiXeD Alias"];
        var term = new Bm25Term("Canonical", aliases); aliases[0] = "mutated";
        AssertEx.Equal("MiXeD Alias", term.Aliases[0]);
        AssertEx.Throws<NotSupportedException>(() => ((IList<string>)term.Aliases).Clear());
        var one = new Bm25MultilingualTokenizer(terms: [term, new("Other", "别名")]);
        var two = new Bm25MultilingualTokenizer(terms: [new("OTHER", "别名"), new("CANONICAL", "mixed   alias")]);
        AssertEx.Equal(one.ConfigurationId, two.ConfigurationId);
        AssertEx.Throws<ArgumentException>(() => new Bm25MultilingualTokenizer(terms: [new("one", "ambiguous"), new("two", "ambiguous")]));
        AssertEx.Throws<ArgumentException>(() => new Bm25MultilingualTokenizer(terms: [new("other", "K8s")]));
        AssertEx.Throws<ArgumentException>(() => new Bm25MultilingualTokenizer(terms: [new("bad\ud800")]));
        AssertEx.Throws<ArgumentException>(() => new Bm25MultilingualTokenizer(terms: [new("bad\0word")]));
        AssertEx.Throws<ArgumentException>(() => new Bm25MultilingualTokenizer(terms: [new(new string('x', 65))]));
        AssertEx.Throws<EngineException>(() => new Bm25MultilingualTokenizer(terms: [new("test", Enumerable.Range(0, 33).Select(i => "alias" + i).ToArray())]));
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        AssertEx.Throws<OperationCanceledException>(() => one.Tokenize("English 中文", cancelled.Token));
        AssertEx.Throws<ArgumentException>(() => one.Tokenize("valid\ud800"));
    }

    private static void Import(TestContext _)
    {
        using var reader = new StringReader("\uFEFF# terms\r\ndata lineage\t数据血缘\tlineage\nmy engine\t猫咪引擎\tMyEngine\n");
        var tokenizer = Bm25MultilingualTokenizer.FromTermDictionary(reader);
        AssertEx.Equal(-1, reader.Peek()); AssertEx.Equal(2, tokenizer.Terms.Count);
        var index = new Bm25Index(tokenizer: tokenizer); index.AddText("lineage", "Data lineage management");
        AssertEx.Equal("lineage", index.Search("数据血缘")[0].DocumentId);
        using var invalid = new StringReader("bad\t\n");
        AssertEx.Throws<ArgumentException>(() => Bm25MultilingualTokenizer.FromTermDictionary(invalid));
        using var oversized = new StringReader(new string('a', 8193));
        AssertEx.Throws<EngineException>(() => Bm25MultilingualTokenizer.FromTermDictionary(oversized));
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        using var source = new StringReader("term");
        AssertEx.Throws<OperationCanceledException>(() => Bm25MultilingualTokenizer.FromTermDictionary(source, cancellationToken: cancelled.Token));
    }

    private static void Roundtrip(TestContext _)
    {
        var tokenizer = new Bm25MultilingualTokenizer([new("猫咪平台")], [new("my runtime", "猫咪运行时")], ["the", "的"], new()
        { SplitIdentifiers = false, Chinese = new() { IncludeSubwords = false, IncludeUnknownBigrams = false } });
        var index = new Bm25Index(new() { ChunkSize = 20, ChunkOverlap = 3 }, tokenizer);
        const string text = "The my runtime 支持猫咪平台以及 Redis running queries。";
        index.AddText("source", text, "混合资料.md");
        using var stream = new MemoryStream(); index.Save(stream); byte[] bytes = stream.ToArray();
        AssertEx.Equal(3, BitConverter.ToInt32(bytes, 8)); stream.Position = 0;
        var restored = Bm25Index.Load(stream); AssertEx.Equal(tokenizer.ConfigurationId, restored.TokenizerConfigurationId);
        foreach (string query in new[] { "猫咪运行时", "Redis", "run", "query" })
            AssertEx.True(index.Search(query).SequenceEqual(restored.Search(query)), query);
        foreach (var hit in restored.Search("Redis run query")) AssertEx.Equal(text.Substring(hit.Start, hit.Length), hit.Text);
        using var again = new MemoryStream(); restored.Save(again);
        AssertEx.True(bytes.SequenceEqual(again.ToArray()));
        var noGlossary = new Bm25Index(tokenizer: new Bm25MultilingualTokenizer(options: new()
        { UseBuiltInTechnicalTerms = false, StemEnglish = false, Chinese = new() { UseBuiltInDictionary = false } }));
        noGlossary.AddText("a", "running"); using var noData = new MemoryStream(); noGlossary.Save(noData); noData.Position = 0;
        AssertEx.Equal(0, Bm25Index.Load(noData).Search("run").Count);
    }

    private static void Legacy(TestContext _)
    {
        var old = new Bm25Index(tokenizer: new Bm25ChineseTokenizer()); old.AddText("old", "running queries");
        using var stream = new MemoryStream(); old.Save(stream);
        AssertEx.Equal(2, BitConverter.ToInt32(stream.ToArray(), 8)); stream.Position = 0;
        var restored = Bm25Index.Load(stream);
        AssertEx.Equal(old.TokenizerConfigurationId, restored.TokenizerConfigurationId);
        AssertEx.Equal(0, restored.Search("run").Count);
        AssertEx.True(old.Search("running").SequenceEqual(restored.Search("running")));
    }

    private static void Corruption(TestContext _)
    {
        var index = new Bm25Index(tokenizer: new Bm25MultilingualTokenizer(terms: [new("my runtime", "猫咪运行时")]));
        index.AddText("a", "my runtime"); using var stream = new MemoryStream(); index.Save(stream);
        byte[] good = stream.ToArray(); int flags = 44 + BitConverter.ToInt32(good, 40);
        int chineseHashLength = flags + 6;
        int chineseHash = chineseHashLength + 4;
        int glossaryHashLength = chineseHash + BitConverter.ToInt32(good, chineseHashLength);
        int glossaryHash = glossaryHashLength + 4;
        int wordCount = glossaryHash + BitConverter.ToInt32(good, glossaryHashLength);
        int termCount = wordCount + 8; // no user words or stops
        int canonical = termCount + 4;
        int aliasCount = canonical + 4 + BitConverter.ToInt32(good, canonical);
        foreach (int offset in new[] { 8, 12, flags, chineseHash, glossaryHash })
        { byte[] bad = (byte[])good.Clone(); bad[offset] = 255; AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(bad))); }
        byte[] excessive = (byte[])good.Clone(); BitConverter.GetBytes(int.MaxValue).CopyTo(excessive, aliasCount);
        AssertEx.Throws<EngineException>(() => Bm25Index.Load(new MemoryStream(excessive)));
        byte[] negative = (byte[])good.Clone(); BitConverter.GetBytes(-1).CopyTo(negative, aliasCount);
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(negative)));
        foreach (int length in new[] { flags, chineseHash, glossaryHash, aliasCount + 2, good.Length - 1 })
            AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(good[..length])));
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(good), tokenizer: new Bm25ChineseTokenizer()));
    }
}
