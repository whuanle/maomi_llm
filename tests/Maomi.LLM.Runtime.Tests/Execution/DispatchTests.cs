using Maomi.LLM.Runtime.Models.Jev;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Tests.Execution;

internal static partial class DispatchTests
{
    internal static IReadOnlyList<TestCase> All => [.. Core, new("jev-500-scalar-avx2-fma-modes", Jev)];

    private static void Jev(TestContext context)
    {
        using JsonDocument vectors = JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("jev/parity_vectors.json")));
        foreach (CpuKernelDispatch dispatch in Modes())
        {
            using LoadedModel loaded = ModuleComposition.CreateLoader(new() { CpuKernels = new() { Mode = dispatch.Mode, Fma = dispatch.UsesFma ? FmaMode.Required : FmaMode.Disabled } }).Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
            using var lease = loaded.AcquireSessionLease(JevRuntime.Instance); JevModel model = new(loaded, lease); int count = 0;
            foreach (JsonElement row in vectors.RootElement.EnumerateArray())
            {
                sbyte[] x = row.GetProperty("x").EnumerateArray().Select(e => e.GetSByte()).ToArray(), h = row.GetProperty("h").EnumerateArray().Select(e => e.GetSByte()).ToArray(), encoded = new sbyte[32];
                model.Encode(x.AsSpan(0, 16), row.GetProperty("name").GetString()!, encoded); AssertEx.True(encoded.SequenceEqual(x));
                JevResult result = model.Forward(x, h);
                AssertEx.True(result.Logits.SequenceEqual(row.GetProperty("logit").EnumerateArray().Select(e => e.GetSByte())));
                AssertEx.True(result.NextState.SequenceEqual(row.GetProperty("h_next").EnumerateArray().Select(e => e.GetSByte())));
                AssertEx.True(result.Scores.SequenceEqual(row.GetProperty("scores").EnumerateArray().Select(e => e.GetByte()))); count++;
            }
            AssertEx.Equal(500, count); Console.WriteLine($"JEV {dispatch.Mode}/FMA={dispatch.UsesFma}: 500 embedding/state/logits/scores exact");
        }
    }

}

