using Maomi.LLM.Runtime.Models.Jev;
using System.Text;
using System.Text.Json;
using System.Buffers.Binary;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class JevSequenceTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("hundred-zero-root-five-step-sequences", Sequences),
        new("interleaved-sessions-reset-and-snapshot-isolation", Isolation),
        new("session-input-validation-and-gate-recovery", Inputs),
        new("session-workspace-managed-allocation", Allocation),
    ];

    private static void Sequences(TestContext context)
    {
        using LoadedModel loaded = Load(context);
        using JsonDocument vectors = JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("jev/parity_vectors.json")));
        byte[] raw = File.ReadAllBytes(context.GetFixturePath("jev/ebpf_jev_model.bin"));
        int count = 0, original = 0, chains = 0;
        foreach (var group in vectors.RootElement.EnumerateArray().GroupBy(v => v.GetProperty("sequence").GetInt32()))
        {
            using JevSession session = loaded.CreateJevSession();
            sbyte[] expectedState = new sbyte[32];
            bool zeroRoot = Signed(group.First().GetProperty("h")).All(v => v == 0);
            int step = 0;
            foreach (JsonElement row in group)
            {
                AssertEx.Equal(step++, row.GetProperty("step").GetInt32());
                sbyte[] features = Signed(row.GetProperty("x"))[..16];
                string name = row.GetProperty("name").GetString()!;
                // Independent rawbin arithmetic oracle carries its own state from zero. Never inject fixture h.
                sbyte[] embedding = JevMathBoundaryTests.EmbeddingOracle(raw.AsSpan(16, 16384).ToArray(), Encoding.UTF8.GetBytes(name), raw[12]);
                sbyte[] combined = features.Concat(embedding).Concat(expectedState).ToArray();
                sbyte[] hidden = JevMathBoundaryTests.DenseOracle(raw.AsSpan(16400, 4096).ToArray(), Bias(raw, 20496, 64), combined, raw[8], 0);
                sbyte[] logits = JevMathBoundaryTests.DenseOracle(raw.AsSpan(20752, 256).ToArray(), Bias(raw, 21008, 4), hidden, raw[9], -128);
                byte[] scores = logits.Select(v => raw[21024 + v + 128]).ToArray();
                expectedState = hidden[..32];
                JevResult result = count % 2 == 0 ? session.Run(features, name) : session.Run(features, Encoding.UTF8.GetBytes(name));
                Same(expectedState, result.NextState); Same(logits, result.Logits); Same(scores, result.Scores);
                sbyte[] actualState = new sbyte[32]; session.CopyState(actualState); Same(expectedState, actualState);
                if (zeroRoot)
                {
                    Same(Signed(row.GetProperty("h_next")), result.NextState);
                    Same(Signed(row.GetProperty("logit")), result.Logits);
                    Same(row.GetProperty("scores").EnumerateArray().Select(v => v.GetByte()).ToArray(), result.Scores);
                    original++;
                }
                count++;
            }
            AssertEx.Equal(5, step); chains++;
        }
        AssertEx.Equal(100, chains); AssertEx.Equal(500, count); AssertEx.Equal(250, original);
        Console.WriteLine("JEV session: 100 zero-root chains / 500 steps PASS (independent rawbin oracle); original zero-root vectors 50 chains / 250 steps PASS; other 50 original roots are nonzero.");
    }

    private static void Isolation(TestContext context)
    {
        using LoadedModel loaded = Load(context);
        using JevSession a = loaded.CreateJevSession(), b = loaded.CreateJevSession(), fresh = loaded.CreateJevSession();
        sbyte[] features = Enumerable.Repeat((sbyte)127, 16).ToArray();
        JevResult old = a.Run(features, "abc");
        sbyte[] saved = old.NextState.ToArray();
        sbyte[] copy = new sbyte[40]; a.CopyState(copy); Same(saved, copy[..32]);
        copy.AsSpan().Fill(-128); features.AsSpan().Fill(-128);
        Same(saved, State(a));
        a.Run(features, "def"); b.Run(features, "def");
        Same(fresh.Run(features, "def").NextState, State(b));
        Same(saved, old.NextState);
        a.Reset(); Same(new sbyte[32], State(a));
        fresh.Reset(); Same(fresh.Run(features, "abc").NextState, a.Run(features, "abc").NextState);
        Same(saved, old.NextState);
        a.Reset(); b.Reset(); fresh.Reset();
        using JevSession controlB = loaded.CreateJevSession();
        for (int step = 0; step < 5; step++)
        {
            features.AsSpan().Fill((sbyte)(step * 19 - 80));
            Same(fresh.Run(features, "stream-A").NextState, a.Run(features, "stream-A").NextState);
            features.AsSpan().Fill((sbyte)(90 - step * 23));
            Same(controlB.Run(features, "stream-B").NextState, b.Run(features, "stream-B").NextState);
        }
        Same(saved, old.NextState);
    }

    private static void Inputs(TestContext context)
    {
        using LoadedModel loaded = Load(context); using JevSession session = loaded.CreateJevSession();
        AssertEx.Throws<ArgumentException>(() => session.Run(new sbyte[15], "abc"));
        AssertEx.Throws<ArgumentException>(() => session.Run(new sbyte[17], "abc"u8));
        AssertEx.Throws<ArgumentNullException>(() => session.Run(new sbyte[16], (string)null!));
        AssertEx.Throws<ArgumentException>(() => session.CopyState(new sbyte[31]));
        Same(new sbyte[32], State(session));
        session.Run(new sbyte[16], new string('界', 1_000_000)); session.Reset();
        Same(new sbyte[32], State(session));
    }

    private static void Allocation(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using (JevSession warm = loaded.CreateJevSession()) { warm.Run(new sbyte[16], "abc"); warm.Reset(); }
        long start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1000; i++) loaded.CreateJevSession().Dispose();
        long constructor = GC.GetAllocatedBytesForCurrentThread() - start;
        using JevSession session = loaded.CreateJevSession();
        sbyte[] features = new sbyte[16], state = new sbyte[32];
        start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1000; i++) { session.Run(features, "abc"); session.CopyState(state); session.Reset(); }
        long run = GC.GetAllocatedBytesForCurrentThread() - start;
        Console.WriteLine($"JEV session allocation: 1000 constructors (lease/reservation/gate/state/math included)={constructor}; 1000 Run/CopyState/Reset (caller-owned snapshots included)={run}; max fixed stack payload=424 bytes.");
        AssertEx.True(constructor / 1000 + 424 + run / 1000 <= 2048, "Session construction, stack and pending result exceed workspace policy.");
        AssertEx.True(run <= 320_000, "Unexpected session hot-path allocation.");
        AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes);
        AssertEx.Equal(1, loader.Budget.ActiveSessions);
    }

    internal static LoadedModel Load(TestContext context) => ModuleComposition.CreateLoader().Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
    internal static sbyte[] State(JevSession session) { sbyte[] state = new sbyte[32]; session.CopyState(state); return state; }
    internal static void Same<T>(IReadOnlyList<T> expected, IReadOnlyList<T> actual)
    {
        AssertEx.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++) AssertEx.Equal(expected[i], actual[i], $"Mismatch at {i}: expected {expected[i]}, actual {actual[i]}.");
    }
    private static sbyte[] Signed(JsonElement array) => array.EnumerateArray().Select(v => v.GetSByte()).ToArray();
    private static int[] Bias(byte[] raw, int offset, int count) => Enumerable.Range(0, count).Select(i => BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(offset + i * 4, 4))).ToArray();
}
