using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    internal static void Capacity(string models, string reference, string synthetic)
    {
        var index = File.ReadAllBytes(Path.Combine(reference, "index.json"));
        Check.Equal(IndexSha256, Digest(index), "frozen capacity reference index");
        using var refs = JsonDocument.Parse(index);
        using var predictions = JsonDocument.Parse(File.ReadAllBytes(VerifyReference(refs.RootElement.GetProperty("files"),
            reference, "m2m100-418m/predictions.json")));
        var row = predictions.RootElement.GetProperty("translations").EnumerateArray().First(r => r.GetProperty("output_ids").GetArrayLength() == 161);
        RunCapacity(Path.Combine(models, "m2m100-418m", "maomi-m2m100-f32"), LargeSha256, Text(row,"id"), new(Text(row,"text")),
            Ids(row,"output_ids"), Text(row,"output"));

        using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(synthetic,"capacity-fixture.json")));
        Check.Equal(SmallSha256, Text(manifest.RootElement,"source_sha256"), "synthetic fixture source");
        var zeros = new int[161];
        zeros[0] = zeros[^1] = 2;
        RunCapacity(synthetic, Text(manifest.RootElement, "sha256"), "synthetic-zero-neural-SMALL-capacity-only", Hello, zeros, "");
    }

    private static void RunCapacity(string dir, string sha, string label, M2M100TranslationRequest req, int[] ids, string expectedText)
    {
        var loader = CreateLoader(sha);
        using var model = loader.Load(Path.Combine(dir,"model.safetensors"));
        var trace = new CapacityTrace();
        using var session = M2M100TranslationSession.Create(model, new() { MaxNewTokens = 160 }, trace);
        var result = session.Run(req);
        Check.Sequence(ids, result.TokenIds, "160-step parity " + label);
        Check.Equal(expectedText, result.Text, "160-step text");
        Check.Equal(160, result.GeneratedTokenCount, "160 generated");
        Check.Equal(true, result.ForcedEos && result.ReachedTokenLimit, "forced final EOS");
        Check.Equal(160, session.Snapshot.CachedTokenCount, "full Core capacity populated");
        Check.Sequence(Enumerable.Range(1,160), trace.Steps, "every full Forward completed");
        Check.Sequence(ids.SkipLast(1), trace.Inputs!, "full 160 cached inputs excluding sampled EOS");
        session.Dispose(); model.Dispose();
        Check.Equal(0L, loader.Budget.ReservedBytes, "capacity teardown");
        Console.WriteLine($"PASS {label} F32 sha256={sha} decoder_steps=160 cached_inputs=160 generated=160 forced_eos=True ids=[{string.Join(',',result.TokenIds)}]");
    }
    private sealed class CapacityTrace : IM2M100Trace
    {
        internal List<int> Steps { get; } = new();
        internal int[]? Inputs;
        public void Checkpoint(M2M100Checkpoint point,int index) { if (point == M2M100Checkpoint.AfterDecoder) Steps.Add(index); }
        public void CachedInputs(ReadOnlySpan<int> ids) => Inputs = ids.ToArray();
    }
}
