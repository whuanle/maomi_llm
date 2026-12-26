using System.Text.Json;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class TokenizerLoadTests
{
    private const int VocabularySize = 151643, MergeCount = 151387;

    internal static void Run(string folder, JevEmbedSpec spec, TestReport report)
    {
        string name = Path.GetFileName(folder) + "/tokenizer-load/";
        byte[] bytes = Assets.Read(Assets.Child(folder, "tokenizer.json"), 12 * 1024 * 1024, spec.TokenizerHash);
        Program.Check(report, name + "pre-cancelled", () =>
        {
            using var source = new CancellationTokenSource();
            source.Cancel();
            try
            {
                using var unexpected = new QwenTokenizer(bytes, source.Token);
            }
            catch (OperationCanceledException ex) when (ex.CancellationToken == source.Token) { return; }
            throw new InvalidOperationException("Tokenizer ignored pre-cancellation.");
        });
        Program.Check(report, name + "full-tables", () =>
        {
            using var tokenizer = new QwenTokenizer(bytes, default);
            using var json = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 32 });
            CheckVocabulary(tokenizer, json.RootElement.GetProperty("model"));
            var expected = json.RootElement.GetProperty("added_tokens").EnumerateArray()
                .Select(t => (Text: t.GetProperty("content").GetString()!, Id: t.GetProperty("id").GetInt32()))
                .OrderByDescending(t => t.Text.Length);
            Program.Require(tokenizer.AddedTokens.SequenceEqual(expected), "Added token text, ID or order differs.");
        });
    }

    private static void CheckVocabulary(QwenTokenizer tokenizer, JsonElement model)
    {
        // Keep the original string-based lookup independent of the optimized loader.
        Dictionary<string, int> vocab = new(VocabularySize, StringComparer.Ordinal);
        foreach (var item in model.GetProperty("vocab").EnumerateObject())
            vocab.Add(item.Name, item.Value.GetInt32());
        Program.Require(vocab.Count == VocabularySize, "Unexpected reference vocabulary size.");

        // Every frozen token is either a byte or the result of exactly one merge.
        bool[] seen = new bool[VocabularySize];
        var bytes = tokenizer.ByteIds;
        Program.Require(bytes.Length == 256, "Unexpected byte alphabet size.");
        int extra = 256;
        for (int b = 0; b < bytes.Length; b++)
        {
            char symbol = (char)(b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255 ? b : extra++);
            int expected = vocab[symbol.ToString()];
            if (bytes[b] != expected || seen[expected])
                throw new InvalidOperationException($"Byte {b} expected unique ID {expected}, got {bytes[b]}.");
            seen[expected] = true;
        }

        var actual = new (ulong Key, int Id)?[MergeCount];
        foreach (var merge in tokenizer.EnumerateMerges())
        {
            if ((uint)merge.Rank >= MergeCount || actual[merge.Rank].HasValue)
                throw new InvalidOperationException($"Invalid or duplicate merge rank {merge.Rank}.");
            actual[merge.Rank] = (merge.Key, merge.Id);
        }
        var merges = model.GetProperty("merges");
        Program.Require(merges.GetArrayLength() == MergeCount, "Unexpected reference merge count.");
        int rank = 0;
        foreach (var pair in merges.EnumerateArray())
        {
            string left = pair[0].GetString()!, right = pair[1].GetString()!;
            ulong key = ((ulong)(uint)vocab[left] << 32) | (uint)vocab[right];
            int id = vocab[left + right];
            if (actual[rank] != (key, id) || seen[id])
                throw new InvalidOperationException($"Merge {rank} expected unique ({key}, {id}), got {actual[rank]}.");
            seen[id] = true;
            rank++;
        }
        Program.Require(Array.IndexOf(seen, false) < 0, "Unverified vocabulary ID.");
    }
}
