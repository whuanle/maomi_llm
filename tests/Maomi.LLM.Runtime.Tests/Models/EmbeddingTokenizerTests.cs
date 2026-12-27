using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class EmbeddingTokenizerTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("wordpiece-index-full-id-range-and-duplicates", IndexCoverage),
        new("basic-specials-cleaning-and-unicode-scalars", Basic),
        new("longest-match-whole-word-unknown-and-char-limit", Words),
        new("total-token-truncation-boundaries-and-strict", Truncation),
        new("unicode-and-utf8-input-cap-validate-after-truncation", InputLimits),
        new("embedding-wrong-kind-factory-before-admission", WrongKind),
    ];
    private static void IndexCoverage(TestContext _)
    {
        string[] vocabulary = Enumerable.Range(0, 65536).Select(i => $"token{i}").ToArray();
        vocabulary[0] = "[PAD]";
        var index = new WordPieceIndex(vocabulary.Length, i => vocabulary[i], default);
        for (int id = 0; id < vocabulary.Length; id++)
            AssertEx.Equal(id, index.Find(vocabulary[id]));
        AssertEx.Equal(-1, index.Find("absent"));

        foreach (string duplicate in new[] { "[PAD]", "token1" })
        {
            string[] invalid = ["[PAD]", "token1", duplicate];
            AssertEx.ThrowsWithCode<EngineException, EngineError>(
                () => new WordPieceIndex(invalid.Length, i => invalid[i], default),
                ex => ex.Code, EngineError.InvalidModelSchema);
        }
    }
    private static BertWordPieceTokenizer Tokenizer()
    {
        string[] tokens = Enumerable.Range(0, 104).Select(i => $"unused{i}").Concat(new[] { "a", "##a", "ab", "i", "[", "]", "cls", "中", "b", "σ" }).ToArray();
        tokens[0] = "[PAD]"; tokens[100] = "[UNK]"; tokens[101] = "[CLS]"; tokens[102] = "[SEP]"; tokens[103] = "[MASK]";
        return new(Array.AsReadOnly(tokens.Select(x => new GgufValue(GgufValueType.String, x)).ToArray()), default);
    }
    private static (int[] Ids, bool Truncated) Encode(BertWordPieceTokenizer tokenizer, string text, bool strict = false)
    { Span<int> ids = stackalloc int[256]; int n = tokenizer.Encode(text, ids, strict, out bool truncated, default); return (ids[..n].ToArray(), truncated); }
    private static void Same(int[] expected, int[] actual) => AssertEx.True(expected.SequenceEqual(actual), $"Expected {string.Join(',', expected)}; actual {string.Join(',', actual)}");
    private static void Basic(TestContext _)
    {
        using var t = Tokenizer(); Same([101,102], Encode(t, "").Ids);
        Same([101,0,101,103,102], Encode(t, "[PAD][CLS][MASK]").Ids);
        Same([101,108,110,109,102], Encode(t, "[CL\0S]").Ids);
        Same([101,106,102], Encode(t, "a\0b").Ids);
        Same([101,107,113,102], Encode(t, "İ Σ").Ids);
        Same([101,104,100,112,102], Encode(t, "a\U00020000b").Ids);
        Same([101,111,104,102], Encode(t, "中 Á\u0301").Ids);
    }
    private static void Words(TestContext _)
    {
        using var t = Tokenizer(); Same([101,106,105,102], Encode(t, "aba").Ids);
        Same([101,100,102], Encode(t, "abc").Ids);
        AssertEx.Equal(102, Encode(t, new string('a', 100)).Ids.Length);
        Same([101,100,102], Encode(t, new string('a', 101)).Ids);
    }
    private static void Truncation(TestContext _)
    {
        using var t = Tokenizer(); var exact = Encode(t, string.Join(' ', Enumerable.Repeat("a", 254)));
        AssertEx.Equal(256, exact.Ids.Length); AssertEx.True(!exact.Truncated); AssertEx.Equal(102, exact.Ids[^1]);
        string excess = string.Join(' ', Enumerable.Repeat("a", 255)); var truncated = Encode(t, excess);
        AssertEx.Equal(256, truncated.Ids.Length); AssertEx.True(truncated.Truncated); Same(exact.Ids, truncated.Ids);
        AssertEx.ThrowsWithCode<EngineException,EngineError>(() => Encode(t, excess, true), x => x.Code, EngineError.InputLimitExceeded);
    }
    private static void InputLimits(TestContext _)
    {
        using var t = Tokenizer(); string prefix = string.Join(' ', Enumerable.Repeat("a", 255));
        foreach (string s in new[] { "\ud800", "\udc00", prefix + "\ud800" }) AssertEx.Throws<ArgumentException>(() => Encode(t,s));
        AssertEx.ThrowsWithCode<EngineException,EngineError>(() => Encode(t, prefix + new string('x',65536)), x => x.Code, EngineError.InputLimitExceeded);
        AssertEx.ThrowsWithCode<EngineException,EngineError>(() => Encode(t, new string('中',21846)), x => x.Code, EngineError.InputLimitExceeded);
        Same([101,100,102], Encode(t, new string('x',65536)).Ids);
    }
    private static void WrongKind(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using var model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        long before = loader.Budget.ReservedBytes;
        AssertEx.ThrowsWithCode<EngineException,EngineError>(() => model.CreateMiniLmEmbeddingSession(), x => x.Code, EngineError.UnsupportedProfile);
        AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(before, loader.Budget.ReservedBytes);
    }
}
