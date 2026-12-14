using Maomi.LLM.Runtime.Models.Jev;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class JevParityTests
{
    internal static IReadOnlyList<TestCase> All { get; } = [new("reference-500-embedding-state-logits-scores", Reference)];

    private static void Reference(TestContext context)
    {
        using LoadedModel loaded = ModuleComposition.CreateLoader().Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using var lease = loaded.AcquireSessionLease(JevRuntime.Instance);
        JevModel model = new(loaded, lease);
        using JsonDocument vectors = JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("jev/parity_vectors.json")));
        int row = 0;
        foreach (JsonElement vector in vectors.RootElement.EnumerateArray())
        {
            sbyte[] x = Signed(vector.GetProperty("x"));
            sbyte[] h = Signed(vector.GetProperty("h"));
            sbyte[] saved = h.ToArray();
            sbyte[] encoded = new sbyte[32];
            model.Encode(x.AsSpan(0, 16), vector.GetProperty("name").GetString()!, encoded);
            Equal(x, encoded, row, "embedding/input");
            JevResult result = model.Forward(x, h);
            Equal(Signed(vector.GetProperty("h_next")), result.NextState, row, "state");
            Equal(Signed(vector.GetProperty("logit")), result.Logits, row, "logits");
            Equal(vector.GetProperty("scores").EnumerateArray().Select(e => e.GetByte()).ToArray(), result.Scores, row, "scores");
            Equal(saved, h, row, "previous state unchanged");
            row++;
        }
        AssertEx.Equal(500, row);
        Console.WriteLine("JEV parity: 500/500 PASS (embedding/state/logits/scores)");
    }

    private static sbyte[] Signed(JsonElement array) => array.EnumerateArray().Select(e => e.GetSByte()).ToArray();
    private static void Equal<T>(IReadOnlyList<T> expected, IReadOnlyList<T> actual, int row, string kind)
    {
        AssertEx.Equal(expected.Count, actual.Count, $"row {row}, {kind} length: expected {expected.Count}, actual {actual.Count}");
        for (int i = 0; i < expected.Count; i++)
            AssertEx.True(EqualityComparer<T>.Default.Equals(expected[i], actual[i]), $"row {row}, {kind}[{i}]: expected {expected[i]}, actual {actual[i]}");
    }
}

