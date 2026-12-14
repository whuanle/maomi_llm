using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using static Maomi.LLM.Embedding.Families.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Families.Tests;

internal static class TokenizerChecks
{
    internal static void Run(string root)
    {
        foreach (var profile in BgeEmbeddingRuntime.Definitions)
        {
            var vocab = File.ReadAllBytes(Path.Combine(root, profile.Id, "vocab.txt"));
            using var tokenizer = BertWordPieceTokenizer.Create(profile, vocab);
            int[] actual = new int[512], expected = new int[512];
            void Compare(string input)
            {
                // U+FFFD routes an ordinary segment through Unicode processing
                // and is explicitly removed by the BERT cleaning rules.
                int a = tokenizer.Encode(input, actual, false, out bool cutA);
                int b = tokenizer.Encode("\uFFFD" + input, expected, false, out bool cutB);
                Require(a == b && cutA == cutB && actual.AsSpan(0, a).SequenceEqual(expected.AsSpan(0, b)),
                    $"ASCII and Unicode tokenization differ for {profile.Id}.");
            }
            for (int c = 0; c < 128; c++) Compare($"He{(char)c}LLo 1{(char)c}2");
            foreach (int length in new[] { 99, 100, 101, 1024 }) Compare(new string('a', length) + "!");
            Compare("a\0b\r\n[PAD][MASK]q[CLaSS]!");
            Compare(string.Join(' ', Enumerable.Repeat("hello", 511)));
            int n = tokenizer.Encode(new string('x', 65536), actual, true, out _);
            Require(n == 3 && actual[1] == 100, "Oversized word must produce one UNK.");
            Code(() => tokenizer.Encode(new string('x', 65537), actual, true, out _), EngineError.InputLimitExceeded);
            const string sample = "Hello, WORLD!\tThis is a text. [MASK]";
            tokenizer.Encode(sample, actual, true, out _);
            long start = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 32; i++) tokenizer.Encode(sample, actual, true, out _);
            Require(GC.GetAllocatedBytesForCurrentThread() == start, "ASCII WordPiece allocated after warmup.");
        }
    }
}
