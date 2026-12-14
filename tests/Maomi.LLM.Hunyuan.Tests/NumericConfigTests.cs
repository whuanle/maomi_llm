using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

static partial class Suite
{
    internal static void NumericConfig(string export, string evidence)
    {
        // Human-specified rational equivalences/counterexamples, passed through the
        // complete config and actual public adapter. No production normalization
        // helper or finite-width numeric conversion computes expected results.
        var cases = new List<(string Field, string Number, bool Accept, string Label)>();
        void Add(string field, bool accept, params string[] numbers)
        {
            foreach (string number in numbers) cases.Add((field, number, accept, field + " case " + cases.Count));
        }
        Add("attention_dropout", true, "0", "0.0", "-0", "-0.000e-1000", "0e+99999999999999999999999999999999999999999999999", "-0e-99999999999999999999999999999999999999999999999");
        Add("attention_dropout", false, "1e-100", "-1e-100", "1e-1000", "-1e-1000", "1e2147483648", "1e-2147483649", "1e9223372036854775808", "1e-9223372036854775809");
        Add("class_num", false, "1e-1000", "-1e-1000");
        Add("rope_scaling.factor", true, "1", "1.0", "1e0", "1E+00", "10e-1", "1000000000000000000000000e-24", "0.000001e6");
        Add("rope_scaling.factor", false, "1.000000000000000000000000000000000000000000000000000000000000001", "0.999999999999999999999999999999999999999999999999999999999999999", "-1", "1e-1000");
        Add("rms_norm_eps", true, "0.000010000", "100e-7", "1.0E-5");
        Add("rms_norm_eps", false, "0.000010000000000000000000000000000000001", "0.000009999999999999999999999999999999999");
        Add("initializer_range", true, "2e-2", "2000e-5");
        Add("initializer_range", false, "0.020000000000000000000000000000001");
        Add("hidden_size", true, "2048000e-3", "2.048e3");
        Add("hidden_size", false, "2048.00000000000000000000000000001");
        Add("rope_scaling.alpha", true, "100000e-2", "1e3");
        Add("rope_scaling.alpha", false, "1000.000000000000000000000000000001");
        // Exponent magnitude can be enormous without expanding the represented
        // value. Each complete config remains within the production 8192-byte cap.
        string huge = new('9', 6000);
        Add("attention_dropout", true, "0e" + huge, "-0e-" + huge);
        Add("attention_dropout", false, "1e" + huge, "-1e-" + huge);
        Add("rope_scaling.factor", true, "1e+" + new string('0', 6000), "1." + new string('0', 6000));
        Add("rope_scaling.factor", false, "1." + new string('0', 5999) + "1");

        string root = Path.Combine(evidence, "numeric-controls");
        Directory.CreateDirectory(root);
        using var fixture = new SparseFixture(export, root);
        fixture.Write();
        byte[] original = File.ReadAllBytes(Path.Combine(export, "config.json"));
        Check.Equal("96abc53dc08ad42af6ec45a2136bb85faeb74720341c50d5cf6fc1b17efb5ab4", Digest(original), "numeric controls pinned config");
        var loader = Loader();
        var baseline = loader.Inspect(fixture.ModelPath);
        Check.True(baseline.ValidatedProfile is HunyuanProfile && baseline.Capability.Issues.Count == 0, "numeric controls valid public baseline");
        string fixtureConfig = Path.Combine(fixture.Root, "config.json");
        using var results = new StreamWriter(new FileStream(Path.Combine(root, "results.jsonl"), FileMode.CreateNew, FileAccess.Write), new UTF8Encoding(false));
        try
        {
            int count = 0, accepted = 0, rejected = 0;
            foreach (var item in cases)
            {
                var config = JsonNode.Parse(original)!.AsObject();
                string[] path = item.Field.Split('.');
                JsonNode owner = config;
                foreach (string segment in path[..^1]) owner = owner[segment]!;
                owner[path[^1]] = JsonNode.Parse(item.Number);
                byte[] changed = Encoding.UTF8.GetBytes(config.ToJsonString());
                Check.True(changed.Length <= HunyuanProfile.MaximumConfigBytes, item.Label + " bounded document");
                // JsonNode must preserve the exact raw counterexample rather than
                // round it before it reaches the production parser/public loader.
                using (var raw = JsonDocument.Parse(changed))
                {
                    var value = raw.RootElement;
                    foreach (string segment in path) value = value.GetProperty(segment);
                    Check.Equal(item.Number, value.GetRawText(), item.Label + " exact test numeric spelling");
                }
                string name = $"case-{count:D3}.json";
                using (var input = new FileStream(Path.Combine(root, name), FileMode.CreateNew, FileAccess.Write)) input.Write(changed);
                bool directAccepted;
                try { HunyuanProfile.ValidateConfig(changed, default); directAccepted = true; }
                catch (EngineException error)
                {
                    Check.Equal(EngineError.InvalidModelSchema, error.Code, item.Label + " direct rejection code");
                    directAccepted = false;
                }
                File.WriteAllBytes(fixtureConfig, changed);
                var inspected = loader.Inspect(fixture.ModelPath);
                bool publicAccepted = inspected.ValidatedProfile is HunyuanProfile;
                var result = new JsonObject
                {
                    ["case"] = count++, ["field"] = item.Field, ["number"] = item.Number,
                    ["expectedAccept"] = item.Accept, ["directAccept"] = directAccepted,
                    ["publicInspectAccept"] = publicAccepted, ["issues"] = inspected.Capability.Issues.Count,
                    ["reservedBytes"] = loader.Budget.ReservedBytes, ["input"] = name, ["sha256"] = Digest(changed)
                };
                results.WriteLine(result.ToJsonString()); results.Flush();
                Check.Equal(item.Accept, directAccepted, item.Label + " direct exact semantics");
                Check.Equal(item.Accept, publicAccepted, item.Label + " public adapter exact semantics");
                if (item.Accept) { Check.Equal(0, inspected.Capability.Issues.Count, item.Label + " valid public issues"); accepted++; }
                else
                {
                    Check.True(inspected.Capability.Issues.Any(x => x.Code == EngineError.InvalidModelSchema), item.Label + " public schema issue");
                    rejected++;
                }
                Check.Equal(0L, loader.Budget.ReservedBytes, item.Label + " public zero ledger");
                Check.Equal(0, loader.Budget.ActiveSessions, item.Label + " public zero sessions");
            }
            byte[] oversized = Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(original) + new string(' ', HunyuanProfile.MaximumConfigBytes));
            Check.ThrowsEngine(EngineError.InvalidModelSchema, () => HunyuanProfile.ValidateConfig(oversized, default), "direct config parser allocation bound");
            Console.WriteLine($"PASS exact JSON numbers: {count} direct+public adapter controls ({accepted} equivalent spellings, {rejected} changed values), 8192-byte bound and zero ledgers");
        }
        finally { File.WriteAllBytes(fixtureConfig, original); }
    }
}
