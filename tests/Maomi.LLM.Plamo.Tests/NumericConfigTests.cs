using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    private static void NumericPublicControls(string export, string references, string evidence)
    {
        string directory = Directory.CreateDirectory(Path.Combine(evidence,"semantic-config-controls")).FullName;
        using var fixture = new SparseFixture(export,directory);
        fixture.Write();
        byte[] original = File.ReadAllBytes(Path.Combine(export,"config.json"));
        var loader = Loader();
        var baseline = loader.Inspect(fixture.ModelPath);
        Check.True(baseline.ValidatedProfile is PlamoProfile,"public closed config baseline");
        string configPath = Path.Combine(fixture.Root,"config.json");
        var root = JsonNode.Parse(original)!;
        var cases = new List<(string Label, bool Accept, byte[] Bytes)>();
        void Add(string label, bool accept, Action<JsonNode> mutate)
        {
            var copy = root.DeepClone(); mutate(copy);
            cases.Add((label,accept,Encoding.UTF8.GetBytes(copy.ToJsonString())));
        }
        // Probe real effective math values and relevant zero fields, not an invented extra key.
        foreach (string tiny in new[] { "1e-100", "-1e-100", "1e-1000000000", "-1e-1000000000" })
        {
            Add("generation-epsilon-cutoff-"+tiny,false,n=>n["maomi_plamo_profile"]!["requestProfile"]!["effectiveSourceGeneration"]!["epsilon_cutoff"] = JsonNode.Parse(tiny));
            Add("generation-diversity-"+tiny,false,n=>n["maomi_plamo_profile"]!["requestProfile"]!["effectiveSourceGeneration"]!["diversity_penalty"] = JsonNode.Parse(tiny));
        }
        Add("equivalent-hidden",true,n=>n["hidden_size"] = JsonNode.Parse("153600e-2"));
        Add("changed-hidden",false,n=>n["hidden_size"] = JsonNode.Parse("1536.000000000000000000000000001"));
        Add("equivalent-epsilon",true,n=>n["rms_norm_eps"] = JsonNode.Parse("100e-8"));
        Add("changed-epsilon",false,n=>n["rms_norm_eps"] = JsonNode.Parse("0.000001000000000000000000000000001"));
        Add("signed-zero-huge-exp",true,n=>n["maomi_plamo_profile"]!["requestProfile"]!["effectiveSourceGeneration"]!["epsilon_cutoff"] = JsonNode.Parse("-0e-"+new string('9',1200)));
        Add("nonzero-huge-exp",false,n=>n["maomi_plamo_profile"]!["requestProfile"]!["effectiveSourceGeneration"]!["epsilon_cutoff"] = JsonNode.Parse("1e-"+new string('9',1200)));
        Add("missing-contextual-decoder",false,n=>n["maomi_plamo_profile"]!.AsObject().Remove("effectiveDecoding"));
        Add("changed-contextual-segments",false,n=>n["maomi_plamo_profile"]!["effectiveDecoding"]!["profileOptions"]!["spacesBetweenSpecialTokens"] = false);
        Add("changed-generation-stop",false,n=>n["maomi_plamo_profile"]!["requestProfile"]!["stopIds"]![0] = 2);
        Add("extra-nested",false,n=>n["maomi_plamo_profile"]!["effectiveDecoding"]!["extra"] = 0);
        Add("changed-type",false,n=>n["hidden_size"] = "1536");
        string compact = root.ToJsonString();
        cases.Add(("nested-duplicate",false,Encoding.UTF8.GetBytes(compact.Replace("\"hidden_size\":1536", "\"hidden_size\":1536,\"hidden_size\":1536",StringComparison.Ordinal))));
        cases.Add(("old-incomplete",false,File.ReadAllBytes(Path.Combine(references,"qualification-addendum-v1","derived-config.json"))));
        cases.Add(("oversized",false,original.Concat(Enumerable.Repeat((byte)' ',65536)).ToArray()));
        using var results = new StreamWriter(Path.Combine(directory,"results.jsonl"),false,new UTF8Encoding(false));
        int index = 0;
        foreach (var test in cases)
        {
            string name = $"case-{index++:D2}.json";
            File.WriteAllBytes(Path.Combine(directory,name),test.Bytes);
            bool direct = true;
            try { PlamoProfile.ValidateConfig(test.Bytes,default); }
            catch (EngineException e) { Check.Equal(EngineError.InvalidModelSchema,e.Code,"config error code"); direct = false; }
            File.WriteAllBytes(configPath,test.Bytes);
            var inspected = loader.Inspect(fixture.ModelPath);
            bool accepted = inspected.ValidatedProfile is PlamoProfile;
            results.WriteLine(new JsonObject { ["label"] = test.Label, ["expectedAccept"] = test.Accept, ["directAccept"] = direct, ["publicAccept"] = accepted, ["input"] = name, ["sha256"] = PlamoProfile.Digest(test.Bytes), ["reservedBytes"] = loader.Budget.ReservedBytes }.ToJsonString());
            results.Flush();
            Check.Equal(test.Accept,direct,test.Label+" direct");
            Check.Equal(test.Accept,accepted,test.Label+" public");
            Check.Equal(0L,loader.Budget.ReservedBytes,test.Label+" zero ledger");
        }
        File.WriteAllBytes(configPath,original);
        Console.WriteLine($"PASS {cases.Count} retained direct/public semantic closed-config controls and zero ledgers");
    }
}
