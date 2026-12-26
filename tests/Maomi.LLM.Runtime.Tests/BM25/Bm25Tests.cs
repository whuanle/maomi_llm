using Maomi.LLM.Runtime.BM25;
using System.Text;

namespace Maomi.LLM.Runtime.Tests.BM25;

internal static class Bm25Tests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("search-snapshot-exact-scores-and-query-limits", SnapshotScores),
        new("search-snapshot-version-isolation", SnapshotIsolation),
        new("search-snapshot-sparse-multiple-terms", SnapshotSparse),
        new("search-snapshot-concurrent-capture", SnapshotCapture),
        new("search-snapshot-reentry-and-cancellation", SnapshotCallbacks),
        new("hand-computed-bm25-score", Score),
        new("query-deduplication-empty-and-ties", Query),
        new("bounded-top-k-ties-and-score-reuse", TopK),
        new("tf-saturation-and-length-normalization", Saturation),
        new("chinese-mixed-width-and-supplementary-han", Chinese),
        new("source-chunk-offsets-and-surrogate-boundaries", Chunks),
        new("update-remove-clear-and-corpus-statistics", Mutations),
        new("owned-results-survive-update", OwnedResults),
        new("invalid-options-inputs-and-unicode", InvalidInputs),
        new("limits-preserve-existing-document", Limits),
        new("cancelled-import-query-and-stream-operations", Cancellation),
        new("batch-import-commits-per-document", Batch),
        new("utf8-file-bom-invalid-and-character-bound", Files),
        new("reader-ownership-and-overlap-limits", Reader),
        new("snapshot-roundtrip-options-scores-and-ownership", Roundtrip),
        new("snapshot-corruption-truncation-and-resource-limits", CorruptSnapshots),
        new("snapshot-multibyte-decoder-block-boundary", DecoderBoundary),
        new("concurrent-read-and-mutation", Concurrent),
        new("concurrent-search-identical-scores-ties-and-offsets", ConcurrentScores),
        new("concurrent-update-save-and-writer-progress", ConcurrentSnapshot),
        new("tokenizer-callbacks-read-index-and-cancel", TokenizerCallbacks),
        new("sparse-scores-and-slot-reuse", SparseScores),
        new("empty-and-punctuation-only-corpora", EmptyCorpus),
    ];

    private static void Near(double expected, double actual) =>
        AssertEx.True(double.IsFinite(actual) && Math.Abs(expected - actual) < 1e-12,
            $"Expected {expected:R}, actual {actual:R}");

    private static void SnapshotScores(TestContext _)
    {
        var index = new Bm25Index(new()
        {
            ChunkSize = 15, ChunkOverlap = 3, MaxResults = int.MaxValue, MaxQueryChars = 80, K1 = 2.1, B = .45
        });
        AssertEx.Equal(0, index.CreateSearchSnapshot().Search("empty").Count);
        index.AddText("empty", "");
        index.AddText("blank", "!!");
        AssertEx.Equal(0, index.CreateSearchSnapshot().Search("anything").Count);

        var random = new Random(1226);
        string[] texts = ["alpha beta", "beta gamma", "alpha gamma delta", "gamma gamma", "请假 审批 API", "alpha beta alpha beta"];
        for (int i = 211; i >= 0; i--)
            index.AddText(i.ToString("D4"), texts[random.Next(texts.Length)], $"source-{i}");
        index.Remove("0017");
        index.AddText("0099", "alpha beta gamma alpha beta gamma");
        var view = index.CreateSearchSnapshot();
        AssertEx.Equal(index.ChunkCount, view.ChunkCount);
        AssertEx.Equal(index.DocumentCount, view.DocumentCount);
        string[] queries = ["miss", "  ! ", "alpha", "beta gamma", "delta alpha", "alpha alpha beta", "请假 API",
            "alpha beta gamma delta", "gamma alpha beta delta alpha", "delta 请假 审批 gamma"];
        foreach (string query in queries)
        {
            foreach (int k in new[] { 1, 2, 5, 23, 100, int.MaxValue })
                AssertEx.True(index.Search(query, k).SequenceEqual(view.Search(query, k)), $"{query}: top {k}");
        }
        AssertEx.Throws<ArgumentException>(() => view.Search("\ud800"));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => view.Search("alpha", 0));
        ExpectLimit(() => view.Search(new string('a', 81)));
    }

    private static void SnapshotSparse(TestContext _)
    {
        var index = new Bm25Index(tokenizer: new Bm25RuleTokenizer());
        for (int i = 0; i < 8192; i++) index.AddText(i.ToString("D4"), "common");
        index.AddText("0030", "x y z");
        index.AddText("0010", "x y z");
        index.AddText("0050", "z");
        var view = index.CreateSearchSnapshot();
        foreach (int k in new[] { 1, 2, 5 })
        {
            AssertEx.True(index.Search("x y z", k).SequenceEqual(view.Search("z y x", k)));
            AssertEx.True(index.Search("common x y z", k).SequenceEqual(view.Search("z y x common", k)));
        }
        AssertEx.Equal("0010", view.Search("x y z", 1).Single().DocumentId);
    }

    private static void SnapshotIsolation(TestContext _)
    {
        var index = new Bm25Index();
        index.AddText("a", "red green blue", "first");
        index.AddText("b", "green green");
        var expected = index.Search("blue green red");
        var view = index.CreateSearchSnapshot();
        index.Remove("b");
        index.AddText("a", "yellow", "second");
        using var stream = new MemoryStream();
        index.Save(stream);
        stream.Position = 0;
        var newer = Bm25Index.Load(stream).CreateSearchSnapshot();
        index.Clear();
        AssertEx.Equal("second", newer.Search("yellow").Single().Source);
        AssertEx.Equal(0, view.Search("yellow").Count);
        AssertEx.Equal(0, newer.Search("red").Count);
        AssertEx.Throws<NotSupportedException>(() => ((IList<Bm25SearchResult>)view.Search("blue")).Clear());
        Parallel.For(0, 512, i =>
        {
            if (i % 8 == 0) index.AddText("a", "replacement");
            AssertEx.True(expected.SequenceEqual(view.Search("red green blue")));
        });
    }

    private static void SnapshotCapture(TestContext _)
    {
        var index = new Bm25Index(new() { ChunkSize = 8, ChunkOverlap = 0 });
        const string query = "red blue";
        index.AddText("item", "red red red red", "red");
        var red = index.Search(query);
        index.AddText("item", "blue", "blue");
        var blue = index.Search(query);
        Parallel.For(0, 256, i =>
        {
            if (i % 3 == 0) index.AddText("item", "red red red red", "red");
            else if (i % 3 == 1) index.AddText("item", "blue", "blue");
            var hits = index.CreateSearchSnapshot().Search(query);
            AssertEx.True(red.SequenceEqual(hits) || blue.SequenceEqual(hits));
        });
    }

    private static void SnapshotCallbacks(TestContext _)
    {
        var tokenizer = new CallbackTokenizer();
        var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("a", "before");
        using var cancel = new CancellationTokenSource();
        var view = index.CreateSearchSnapshot();
        tokenizer.OnTokenize = () =>
        {
            index.AddText("a", "after");
            AssertEx.Equal("before", view.Search("before").Single().Text);
            cancel.Cancel();
        };
        AssertEx.Throws<OperationCanceledException>(() => view.Search("before", cancellationToken: cancel.Token));
        AssertEx.Throws<OperationCanceledException>(() => index.CreateSearchSnapshot(cancel.Token));
        AssertEx.Equal("before", view.Search("before").Single().Text);
        AssertEx.Equal("after", index.Search("after").Single().Text);
    }

    private static void Score(TestContext _)
    {
        var index = new Bm25Index();
        index.AddText("1", "a a b"); index.AddText("2", "b c");
        var hit = index.Search("a").Single();
        Near(Math.Log(2) * 4.4 / (2 + 1.2 * (.25 + .75 * 3 / 2.5)), hit.Score);
        AssertEx.Equal("1", hit.DocumentId);
    }

    private static void Query(TestContext _)
    {
        var index = new Bm25Index();
        AssertEx.Equal(0, index.Search("a").Count);
        index.AddText("z", "a"); index.AddText("a", "a");
        AssertEx.Equal("a", index.Search("a")[0].DocumentId);
        Near(index.Search("a")[0].Score, index.Search("a a a")[0].Score);
        AssertEx.Equal(0, index.Search("missing").Count);
        AssertEx.Equal(0, index.Search("  ! ").Count);
        AssertEx.Equal(1, index.Search("a", 1).Count);
    }

    private static void Saturation(TestContext _)
    {
        var index = new Bm25Index(new() { B = 0 });
        index.AddText("1", "a"); index.AddText("2", "a a a a");
        var hits = index.Search("a");
        AssertEx.Equal("2", hits[0].DocumentId);
        AssertEx.True(hits[0].Score > hits[1].Score && hits[0].Score < 4 * hits[1].Score);
        index = new(); index.AddText("short", "a"); index.AddText("long", "a b b b b");
        AssertEx.Equal("short", index.Search("a")[0].DocumentId);
        Near(index.Search("a b")[0].Score, index.Search("b a")[0].Score);
    }

    private static void TopK(TestContext _)
    {
        var index = new Bm25Index(new() { MaxResults = int.MaxValue, B = 0 });
        for (int i = 156; i >= 0; i--)
            index.AddText(i.ToString("D3"), i % 3 == 0 ? "alpha beta beta" : "alpha");
        var full = index.Search("alpha beta", int.MaxValue);
        AssertEx.Equal(157, full.Count);
        string[] expected = Enumerable.Range(0, 157).OrderBy(i => i % 3 != 0).Select(i => i.ToString("D3")).ToArray();
        AssertEx.True(expected.SequenceEqual(full.Select(x => x.DocumentId)));
        foreach (int k in new[] { 1, 5, 52, 53, 54, 99, 157, 160 })
        {
            var single = index.Search("alpha", k);
            AssertEx.True(single.All(x => x.Score == single[0].Score));
            AssertEx.True(full.Take(k).SequenceEqual(index.Search("beta alpha beta", k)));
        }
    }

    private static void Chinese(TestContext _)
    {
        var index = new Bm25Index();
        index.AddText("policy", "员工请假申请由主管审批，API v2 使用令牌。", "员工手册.md");
        index.AddText("billing", "发票报销流程与财务付款。");
        AssertEx.Equal("policy", index.Search("请假审批")[0].DocumentId);
        AssertEx.Equal("policy", index.Search("ＡＰＩ V2")[0].DocumentId);
        index.AddText("han", "\U00020000中文");
        AssertEx.Equal("han", index.Search("\U00020000")[0].DocumentId);
        index.AddText("unicode", "Café １２３ foo_bar");
        AssertEx.Equal("unicode", index.Search("Cafe\u0301 123 foo")[0].DocumentId);
        // Punctuation must not manufacture a CJK bigram across two separate words.
        var terms = Bm25Tokenizer.Frequencies("中，文", default);
        AssertEx.True(terms.ContainsKey("中") && terms.ContainsKey("文") && !terms.ContainsKey("中文"));
    }

    private static void Chunks(TestContext _)
    {
        const string text = "甲乙\U00020000丙丁戊己庚辛壬癸";
        var index = new Bm25Index(new() { ChunkSize = 5, ChunkOverlap = 2 });
        index.AddText("doc", text, "source.md");
        var hits = index.Search(text, 100).OrderBy(x => x.Start).ToArray();
        AssertEx.Equal(index.ChunkCount, hits.Length);
        int covered = 0;
        foreach (var hit in hits)
        {
            AssertEx.Equal(text.Substring(hit.Start, hit.Length), hit.Text);
            AssertEx.Equal("source.md", hit.Source);
            AssertEx.True(hit.Start <= covered && hit.Length <= 5);
            AssertEx.True(!char.IsLowSurrogate(hit.Text[0]) && !char.IsHighSurrogate(hit.Text[^1]));
            covered = Math.Max(covered, hit.Start + hit.Length);
        }
        AssertEx.Equal(text.Length, covered);
        var tiny = new Bm25Index(new() { ChunkSize = 2, ChunkOverlap = 0 });
        tiny.AddText("tiny", "甲\U00020000乙");
        AssertEx.Equal(3, tiny.ChunkCount);
        AssertEx.Equal(3, tiny.Search("甲\U00020000乙").Count);
    }

    private static void Mutations(TestContext _)
    {
        var index = new Bm25Index();
        index.AddText("a", "old old"); index.AddText("b", "keep");
        index.AddOrUpdate(new("a", "new", "updated.txt"));
        AssertEx.Equal(2, index.DocumentCount); AssertEx.Equal(2, index.ChunkCount);
        AssertEx.Equal(0, index.Search("old").Count);
        AssertEx.True(index.Remove("b")); AssertEx.True(!index.Remove("missing"));
        var fresh = new Bm25Index(); fresh.AddText("a", "new");
        Near(fresh.Search("new")[0].Score, index.Search("new")[0].Score);
        index.Clear(); AssertEx.Equal(0, index.DocumentCount); AssertEx.Equal(0, index.ChunkCount);
        index.AddText("c", "new"); Near(fresh.Search("new")[0].Score, index.Search("new")[0].Score);
    }

    private static void OwnedResults(TestContext _)
    {
        var index = new Bm25Index(); index.AddText("id", "old", "one");
        var hits = index.Search("old");
        index.AddText("id", "new", "two"); index.Clear();
        AssertEx.Equal("old", hits[0].Text); AssertEx.Equal("one", hits[0].Source);
        AssertEx.Throws<NotSupportedException>(() => ((IList<Bm25SearchResult>)hits).Clear());
    }

    private static void InvalidInputs(TestContext _)
    {
        foreach (var options in new Bm25Options[]
        {
            new() { K1 = double.NaN }, new() { K1 = 0 }, new() { B = double.PositiveInfinity },
            new() { B = 1.1 }, new() { B = -.1 }, new() { ChunkSize = 1 },
            new() { ChunkOverlap = 999 }, new() { MaxDocuments = 0 }, new() { MaxDocumentChars = int.MaxValue }
        }) AssertEx.Throws<ArgumentOutOfRangeException>(() => new Bm25Index(options));
        var index = new Bm25Index();
        AssertEx.Throws<ArgumentException>(() => index.AddText(" ", "text"));
        AssertEx.Throws<ArgumentNullException>(() => index.AddText("id", null!));
        foreach (string bad in new[] { "\ud800", "hello\udc00", "\ud800x" })
        {
            AssertEx.Throws<ArgumentException>(() => index.AddText("id", bad));
            AssertEx.Throws<ArgumentException>(() => index.Search(bad));
        }
        AssertEx.Throws<ArgumentOutOfRangeException>(() => index.Search("text", 0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => index.Search("text", 101));
        ExpectLimit(() => index.AddText(new string('x', 1025), "a"));
        ExpectLimit(() => index.AddText("id", "a", new string('x', 8193)));
        ExpectLimit(() => index.Search(new string('x', 4097)));
    }

    private static void ExpectLimit(Action action) =>
        AssertEx.ThrowsWithCode<EngineException, EngineError>(action, x => x.Code, EngineError.InputLimitExceeded);

    private static void Limits(TestContext _)
    {
        var index = new Bm25Index(new() { MaxDocumentChars = 5, MaxTotalChars = 6, MaxDocuments = 2 });
        index.AddText("a", "old"); index.AddText("b", "new");
        ExpectLimit(() => index.AddText("c", ""));
        ExpectLimit(() => index.AddText("a", "large"));
        ExpectLimit(() => index.AddText("a", "larger"));
        AssertEx.Equal("old", index.Search("old")[0].Text);
        AssertEx.Equal(2, index.DocumentCount);
        index.Remove("b"); index.AddText("a", "large");
        var chunks = new Bm25Index(new() { ChunkSize = 4, ChunkOverlap = 0, MaxChunks = 1 });
        chunks.AddText("a", "old");
        ExpectLimit(() => chunks.AddText("a", "12345678"));
        AssertEx.Equal("old", chunks.Search("old")[0].Text);
        AssertEx.Equal(1, chunks.ChunkCount);
    }

    private static void Cancellation(TestContext _)
    {
        var index = new Bm25Index(); index.AddText("a", "old");
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        AssertEx.Throws<OperationCanceledException>(() => index.AddText("a", "new", cancellationToken: cancelled.Token));
        AssertEx.Throws<OperationCanceledException>(() => index.Search("old", cancellationToken: cancelled.Token));
        using var stream = new MemoryStream();
        AssertEx.Throws<OperationCanceledException>(() => index.Save(stream, cancelled.Token));
        AssertEx.Equal(0L, stream.Length);
        AssertEx.Throws<OperationCanceledException>(() => Bm25Index.Load(stream, cancellationToken: cancelled.Token));
        using var reader = new StringReader("new");
        AssertEx.Throws<OperationCanceledException>(() => index.AddReader("a", reader, cancellationToken: cancelled.Token));
        AssertEx.Equal("old", index.Search("old")[0].Text);
        using var during = new CancellationTokenSource();
        using var interrupting = new CancellingReader(during);
        AssertEx.Throws<OperationCanceledException>(() => index.AddReader("a", interrupting, cancellationToken: during.Token));
        AssertEx.Equal("old", index.Search("old")[0].Text);
    }

    private sealed class CancellingReader(CancellationTokenSource cancellation) : TextReader
    {
        public override int Read(char[] buffer, int index, int count)
        { buffer[index] = 'x'; cancellation.Cancel(); return 1; }
    }

    private static void Batch(TestContext _)
    {
        var index = new Bm25Index();
        AssertEx.Throws<ArgumentException>(() => index.AddDocuments([new("good", "text"), new("", "bad")]));
        AssertEx.Equal(1, index.DocumentCount);
        AssertEx.Equal("good", index.Search("text")[0].DocumentId);
    }

    private static void Files(TestContext context)
    {
        using var temporary = context.CreateTemporaryDirectory();
        string path = Path.Combine(temporary.DirectoryPath, "sample.md");
        File.WriteAllText(path, "请假 API", new UTF8Encoding(true));
        var index = new Bm25Index(); index.AddFile(path, "file");
        var hit = index.Search("请假")[0];
        AssertEx.Equal("请假 API", hit.Text); AssertEx.Equal(Path.GetFullPath(path), hit.Source);
        File.WriteAllBytes(path, [0xff, 0xfe, 0x61, 0]);
        AssertEx.Throws<DecoderFallbackException>(() => index.AddFile(path, "file"));
        AssertEx.Equal("请假 API", index.Search("API")[0].Text);
        var small = new Bm25Index(new() { MaxDocumentChars = 3 });
        File.WriteAllText(path, "中文甲", new UTF8Encoding(true)); small.AddFile(path);
        AssertEx.Equal(1, small.DocumentCount);
        File.WriteAllText(path, "中文甲乙", new UTF8Encoding(false));
        ExpectLimit(() => small.AddFile(path));
        File.WriteAllText(path, new string('a', 16), new UTF8Encoding(false));
        ExpectLimit(() => small.AddFile(path));
    }

    private static void Reader(TestContext _)
    {
        var index = new Bm25Index();
        using var reader = new StringReader("reader source");
        index.AddReader("reader", reader, "extracted.pdf");
        AssertEx.Equal(-1, reader.Peek());
        AssertEx.Equal("extracted.pdf", index.Search("source")[0].Source);
        var small = new Bm25Index(new() { MaxTotalChars = 3 });
        using var excess = new StringReader("1234");
        ExpectLimit(() => small.AddReader("large", excess));
        AssertEx.Equal(0, small.DocumentCount);
    }

    private static void Roundtrip(TestContext _)
    {
        var index = new Bm25Index(new() { K1 = 1.7, B = .3, ChunkSize = 8, ChunkOverlap = 2 });
        index.AddDocuments([new("one", "甲乙丙丁，请假审批 API", "手册.md"), new("empty", ""), new("two", "api api")]);
        using var stream = new MemoryStream(); index.Save(stream);
        AssertEx.True(stream.CanWrite); byte[] first = stream.ToArray(); stream.Position = 0;
        var restored = Bm25Index.Load(stream);
        AssertEx.True(stream.CanRead); AssertEx.Equal(3, restored.DocumentCount);
        AssertEx.Equal(index.ChunkCount, restored.ChunkCount);
        Near(1.7, restored.Options.K1); AssertEx.Equal(8, restored.Options.ChunkSize);
        AssertEx.True(index.Search("请假 api").SequenceEqual(restored.Search("请假 api")));
        using var second = new MemoryStream(); restored.Save(second);
        AssertEx.True(first.SequenceEqual(second.ToArray()));
    }

    private static void CorruptSnapshots(TestContext _)
    {
        // The explicit rule profile has a fixed source-record header, as in the v1 codec.
        var index = new Bm25Index(tokenizer: new Bm25RuleTokenizer()); index.AddText("a", "text");
        using var stream = new MemoryStream(); index.Save(stream); byte[] good = stream.ToArray();
        foreach (int length in new[] { 0, 7, 10, 30, good.Length - 1 })
            AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(good[..length])));
        foreach (int offset in new[] { 0, 8, 12 })
        {
            byte[] bad = (byte[])good.Clone(); bad[offset] = 255;
            AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(bad)));
        }
        byte[] invalidOptions = (byte[])good.Clone(); BitConverter.GetBytes(double.NaN).CopyTo(invalidOptions, 16);
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(invalidOptions)));
        byte[] excess = (byte[])good.Clone(); BitConverter.GetBytes(int.MaxValue).CopyTo(excess, 44);
        ExpectLimit(() => Bm25Index.Load(new MemoryStream(excess)));
        byte[] malformed = (byte[])good.Clone(); malformed[48] = 255;
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(malformed)));
        byte[] marker = (byte[])good.Clone(); marker[49] = 2;
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(marker)));
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream([.. good, 0])));
        ExpectLimit(() => Bm25Index.Load(new MemoryStream(good), new() { MaxDocumentChars = 3 }));
        // Duplicate serialized source IDs must fail instead of silently replacing evidence.
        var duplicate = new Bm25Index(tokenizer: new Bm25RuleTokenizer()); duplicate.AddText("a", "text"); duplicate.AddText("b", "text");
        using var duplicates = new MemoryStream(); duplicate.Save(duplicates);
        byte[] duplicateBytes = duplicates.ToArray();
        // Record: len(4), ID(1), nullable marker(1), text length(4), text(4) = 14 bytes.
        duplicateBytes[48 + 14] = (byte)'a';
        AssertEx.Throws<InvalidDataException>(() => Bm25Index.Load(new MemoryStream(duplicateBytes)));
        ExpectLimit(() => Bm25Index.Load(new MemoryStream(duplicateBytes), new() { MaxDocuments = 1 }));
    }

    private static void DecoderBoundary(TestContext _)
    {
        // 4095 ASCII bytes then a four-byte scalar split across decoder blocks.
        string text = new string('a', 4095) + "\U00020000" + new string('b', 4096);
        var index = new Bm25Index(); index.AddText("a", text);
        using var stream = new MemoryStream(); index.Save(stream); stream.Position = 0;
        var restored = Bm25Index.Load(stream);
        AssertEx.True(index.Search("\U00020000").SequenceEqual(restored.Search("\U00020000")));
    }

    private static void Concurrent(TestContext _)
    {
        var index = new Bm25Index(); index.AddText("base", "common");
        Parallel.For(0, 100, i =>
        {
            string id = i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            index.AddText(id, "common 中文");
            AssertEx.True(index.Search("common").All(x => double.IsFinite(x.Score) && x.Score > 0));
            if (i % 2 == 0) index.Remove(id);
        });
        AssertEx.Equal(51, index.DocumentCount); AssertEx.Equal(51, index.ChunkCount);
    }

    private static void ConcurrentScores(TestContext _)
    {
        var index = new Bm25Index(new() { ChunkSize = 12, ChunkOverlap = 2 });
        for (int i = 256; i >= 0; i--)
            index.AddText(i.ToString("D3"), i % 4 == 0 ? "alpha alpha beta 中文" : "alpha gamma beta 中文");
        string[] queries = ["alpha", "alpha beta 中文", "gamma", "gamma 中文", "missing", "beta alpha alpha"];
        var expected = queries.Select(query => index.Search(query, 23)).ToArray();
        Parallel.For(0, 512, i =>
        {
            int j = i % queries.Length;
            AssertEx.True(expected[j].SequenceEqual(index.Search(queries[j], 23)));
        });
    }

    private static void ConcurrentSnapshot(TestContext _)
    {
        var index = new Bm25Index(new() { ChunkSize = 8, ChunkOverlap = 0 });
        const string query = "base red blue";
        index.AddText("base", "base");
        index.AddText("item", "red red red red", "A");
        var red = index.Search(query);
        index.AddText("item", "blue", "B");
        var blue = index.Search(query);
        void Check(Bm25Index target)
        {
            var hits = target.Search(query);
            AssertEx.True(red.SequenceEqual(hits) || blue.SequenceEqual(hits));
        }

        using var stop = new CancellationTokenSource();
        using var ready = new CountdownEvent(4);
        var readers = Enumerable.Range(0, 4).Select(i => Task.Factory.StartNew(() =>
        {
            Check(index);
            ready.Signal();
            while (!stop.IsCancellationRequested)
            {
                if (i != 0) { Check(index); continue; }
                using var stream = new MemoryStream();
                index.Save(stream);
                stream.Position = 0;
                Check(Bm25Index.Load(stream));
            }
        }, TaskCreationOptions.LongRunning)).ToArray();
        try
        {
            AssertEx.True(ready.Wait(TimeSpan.FromSeconds(10)));
            var writer = Task.Factory.StartNew(() =>
            {
                for (int i = 0; i < 100; i++)
                {
                    index.AddText("item", "red red red red", "A");
                    index.AddText("item", "blue", "B");
                }
            }, TaskCreationOptions.LongRunning);
            AssertEx.True(writer.Wait(TimeSpan.FromSeconds(10)), "Writer stalled under continuous reads.");
        }
        finally
        {
            stop.Cancel();
            AssertEx.True(Task.WaitAll(readers, TimeSpan.FromSeconds(10)));
        }
        AssertEx.True(blue.SequenceEqual(index.Search(query)));
    }

    private static void TokenizerCallbacks(TestContext _)
    {
        var tokenizer = new CallbackTokenizer();
        var index = new Bm25Index(tokenizer: tokenizer);
        index.AddText("item", "old");
        using var cancel = new CancellationTokenSource();
        tokenizer.OnTokenize = () =>
        {
            AssertEx.Equal(1, index.DocumentCount);
            AssertEx.Equal("old", index.Search("old").Single().Text);
            cancel.Cancel();
        };
        AssertEx.Throws<OperationCanceledException>(() => index.AddText("item", "new", cancellationToken: cancel.Token));
        AssertEx.Equal("old", index.Search("old").Single().Text);
        using var query = new CancellationTokenSource();
        tokenizer.OnTokenize = query.Cancel;
        AssertEx.Throws<OperationCanceledException>(() => index.Search("old", cancellationToken: query.Token));
        AssertEx.Equal("old", index.Search("old").Single().Text);
    }

    private sealed class CallbackTokenizer : IBm25Tokenizer
    {
        public string ConfigurationId => "callback-test";
        internal Action? OnTokenize { get; set; }
        public IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default)
        {
            var callback = OnTokenize;
            OnTokenize = null;
            callback?.Invoke();
            return [text];
        }
    }

    private static void SparseScores(TestContext _)
    {
        var index = new Bm25Index(tokenizer: new Bm25RuleTokenizer());
        for (int i = 0; i < 4096; i++) index.AddText(i.ToString("D4"), "common");
        index.AddText("0010", "rare blue");
        index.AddText("0200", "rare");
        var sparse = index.Search("blue rare");
        AssertEx.Equal(2, sparse.Count);
        AssertEx.Equal("0010", sparse[0].DocumentId);
        AssertEx.True(index.Remove("0010"));
        index.AddText("4096", "common");
        AssertEx.Equal("0200", index.Search("blue rare").Single().DocumentId);
        index.Remove("4096");
        index.AddText("0010", "rare blue");
        AssertEx.True(sparse.SequenceEqual(index.Search("rare blue")));
        index.Clear();
        index.AddText("new", "blue");
        AssertEx.Equal("new", index.Search("rare blue").Single().DocumentId);
    }

    private static void EmptyCorpus(TestContext _)
    {
        var index = new Bm25Index(); index.AddText("empty", ""); index.AddText("punctuation", "  ! 。 ");
        AssertEx.Equal(2, index.DocumentCount); AssertEx.Equal(1, index.ChunkCount);
        AssertEx.Equal(0, index.Search("a").Count);
        index.AddText("real", "a"); AssertEx.True(double.IsFinite(index.Search("a")[0].Score));
    }
}
