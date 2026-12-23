using System.Text.Json;
using Maomi.LLM.Runtime;

#if JEVOS_Q4
namespace Maomi.LLM.JevOS.Q4.Tests;
#else
namespace Maomi.LLM.JevOS.Tests;
#endif

// Accepts the real tokenizer/session entry point so the same fixtures can exercise a packaged public consumer.
internal static class TokenizerTests
{
    internal static int Run(Func<string, bool, int, CancellationToken, int[]> encode, string fixturePath)
    {
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllBytes(fixturePath));
        if (fixture.RootElement.GetProperty("upstreamDigestDifferences").GetArrayLength() != 0)
            throw new InvalidOperationException("HF reference differs from frozen upstream tokenizer goldens.");
        int checks = 0;
        foreach (JsonElement item in fixture.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = item.GetProperty("name").GetString()!;
            string text = item.GetProperty("text").GetString()!;
            bool addBos = item.GetProperty("addBos").GetBoolean();
            int limit = item.GetProperty("maxTokens").GetInt32();
            JsonElement ids = item.GetProperty("ids");
            if (ids.ValueKind == JsonValueKind.Null)
                ExpectLimit(() => encode(text, addBos, limit, default), name);
            else
            {
                int[] expected = ids.EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] actual = encode(text, addBos, limit, default);
                if (!actual.AsSpan().SequenceEqual(expected))
                    throw new InvalidOperationException($"Tokenizer golden {name}: expected [{string.Join(' ', expected)}], got [{string.Join(' ', actual)}].");
            }
            checks++;
        }
        foreach (int limit in new[] { -1, 0, 513, int.MaxValue })
        { ExpectLimit(() => encode("a", false, limit, default), $"limit {limit}"); checks++; }
        ExpectLimit(() => encode(new string('x', 32769), false, 512, default), "UTF-8 byte limit"); checks++;
        ExpectLimit(() => encode(new string('x', 1_000_000) + "\ud800", false, 512, default), "oversized UTF-16 length is rejected before Unicode scanning"); checks++;
        ExpectLimit(() => encode(new string('\u4e2d', 10923), false, 512, default), "UTF-8 byte limit uses bytes"); checks++;
        ExpectLimit(() => encode("<s>", true, 1, default), "BOS counts toward token limit"); checks++;
        ExpectLimit(() => encode(string.Concat(Enumerable.Repeat("<s>", 513)), false, 512, default), "no token truncation"); checks++;
        int[] boundary = encode(string.Concat(Enumerable.Repeat("<s>", 512)), false, 512, default);
        if (boundary.Length != 512 || boundary.Any(x => x != 0)) throw new InvalidOperationException("512-token boundary failed.");
        checks++;
        foreach (string text in new[] { "\ud800", "\udfff", "abc\ud800def", "\udc00\ud800" })
        {
            try { encode(text, false, 512, default); }
            catch (ArgumentException) { checks++; continue; }
            throw new InvalidOperationException("Invalid UTF-16 was accepted.");
        }
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        ExpectCancellation(() => encode(new string('x', 32769), false, 512, cancelled.Token), "oversized input"); checks++;
        ExpectCancellation(() => encode("Cancellation", false, 512, cancelled.Token), "ordinary input");
        return checks + 1;
    }

    private static void ExpectLimit(Action action, string name)
    {
        try { action(); }
        catch (EngineException ex) when (ex.Code == EngineError.InputLimitExceeded) { return; }
        throw new InvalidOperationException($"Tokenizer failed to reject {name}.");
    }

    private static void ExpectCancellation(Action action, string name)
    {
        try { action(); }
        catch (OperationCanceledException) { return; }
        throw new InvalidOperationException($"Tokenizer ignored cancellation for {name}.");
    }
}
