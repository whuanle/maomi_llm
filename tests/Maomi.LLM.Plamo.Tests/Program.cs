using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

try
{
    if (args is ["--q4-weights" or "--q6-weights" or "--q8-weights", var weightsFile])
    {
        Suite.CheckQuantizedWeights(weightsFile, args[0] switch { "--q4-weights" => 12u, "--q6-weights" => 14u, _ => 8u });
        return 0;
    }
    if (args is ["--quant-file", var quantized]) { Suite.CheckQuantizedFile(quantized, "maomiplamo"); return 0; }
    if (args is ["--batch", var batchRoot]) { Suite.CheckBatch(batchRoot).GetAwaiter().GetResult(); return 0; }
    if (args is ["--workspace"])
    {
        var b = new PlamoBuffers(new byte[PlamoBuffers.Bytes]);
        Check.True(!b.BatchLogits(3).Overlaps(b.Norm(3)) && !b.BatchLogits(3).Overlaps(b.Tile), "batch logits");
        const int n = PlamoBuffers.Rows;
        var fused = b.GateUp(n);
        Check.True(!fused[..(fused.Length / 2)].Overlaps(b.Projected(n)), "compacted gate product must survive down projection");
        Check.True(!b.Attended(n).Overlaps(b.Projected(n)), "attention projection input");
        Check.True(!fused.Overlaps(b.Tile) && !b.CachedValues(PlamoBuffers.CacheRows).Overlaps(b.Tile), "projection fallback");
        Check.True(!b.Logits.Overlaps(b.Norm(n)) && !b.Logits.Overlaps(b.Tile), "vocabulary projection");
        Check.True(!b.Scores.Overlaps(b.CachedValues(PlamoBuffers.CacheRows)) && !b.Scores.Overlaps(b.Tile[PlamoBuffers.CacheRows..]),
            "attention scores fit in the inactive projection tile");
        Check.Equal(33091584, PlamoBuffers.Bytes, "bounded scratch");
        Console.WriteLine("PASS Plamo maximum workspace layout");
        return 0;
    }
    if (args.Length == 5 && args[0] == "--source-boundaries")
    {
        Suite.SourceBoundaries(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]),args[4]);
        return 0;
    }
    if (args.Length == 3 && args[0] == "--runtime-acceptance")
    {
        Suite.RuntimeAcceptance(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]));
        return 0;
    }
    if (args.Length == 6 && args[0] == "--capacity")
    {
        Suite.Capacity(Path.GetFullPath(args[1]),Path.GetFullPath(args[2]),Path.GetFullPath(args[3]),Path.GetFullPath(args[4]),args[5]);
        return 0;
    }
    if (args.Length == 4 && args[0] == "--acceptance")
    {
        Suite.Acceptance(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]));
        return 0;
    }
    if (args.Length == 4 && args[0] is "--network" or "--network-scalar" or "--network-parallel")
    {
        Suite.ForceScalar=args[0]=="--network-scalar";
        Suite.Network(Path.GetFullPath(args[1]), Path.GetFullPath(args[2]), Path.GetFullPath(args[3]), args[0] == "--network-parallel");
        return 0;
    }
    if (args.Length != 3) throw new ArgumentException("Supply corrected export, full plamo reference root and unique evidence directory.");
    Suite.Run(Path.GetFullPath(args[0]), Path.GetFullPath(args[1]), Path.GetFullPath(args[2]));
    return 0;
}
catch (Exception error) { Console.Error.WriteLine(error); return 1; }

static partial class Suite
{
    internal static bool ForceScalar;
    internal static void Run(string export, string references, string evidence)
    {
        Directory.CreateDirectory(evidence);
        VerifyIdentity(Path.Combine(references, "task1-release-v2.json"), "48ecb5269a3afca64069ec257bb274e05acf80759191936bffb51d63be10f4f3");
        foreach (var (directory, digest) in new[] {
            ("reference-v1", "5490cb20b2263243b1c3ebe34520c8b3b1d7d92939dfb4e1b66c5322ed840ff8"),
            ("qualification-addendum-v1", "6b3e067d92d8cd67349e7466013251604cea1fe6c38b0abc5d44b6bdf52ce26c"),
            ("decoder-correction-v2", "c577ff7346767a0b9aa234890e1c471e82b2caf073d8450e29773d77cb3e72c9") })
        {
            string root = Path.Combine(references, directory);
            VerifyIdentity(Path.Combine(root, "index.json"), digest);
            using var index = Read(root, "index.json");
            foreach (var entry in index.RootElement.GetProperty("files").EnumerateObject()) VerifyFile(Path.Combine(root, entry.Name), entry.Value);
        }
        ConfigTests(export, references);
        var loader = Loader(PlamoProfile.ModelDigest);
        string model = Path.Combine(export, "model.safetensors");
        using var owner = loader.Load(model);
        Check.Equal(1786056969UL, owner.Descriptor.FileBytes!.Value, "qualified model bytes and full SHA verified by loader");
        Check.Equal("maomiplamo", owner.Descriptor.Architecture, "architecture");
        Check.Equal(174, owner.Descriptor.Tensors.Count, "exact tensors");
        Check.Equal(PlamoProfile.ConstantAllowance, owner.Descriptor.EstimatedConstantBytes!.Value, "constant allowance");
        Check.ThrowsEngine(EngineError.UnsupportedProfile,()=>owner.AcquireSessionLease(new PlamoAdapter()),"same types with different adapter identity rejected");
        using var lease = owner.AcquireSessionLease(PlamoTranslationRuntime.Instance);
        Check.Equal(0UL, lease.Profile.SessionWorkspaceBytes, "foundation workspace");
        using var manifest = Read(export, "export-manifest.json");
        ulong count = 0;
        foreach (var spec in manifest.RootElement.GetProperty("neuralTensors").EnumerateObject())
        {
            var tensor = lease.Profile.Tensors[lease.Profile.Slot(spec.Name)];
            Check.Equal("BF16", tensor.SourceDtype, spec.Name);
            Check.Sequence(spec.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetUInt64()).Reverse(), tensor.Dimensions, "shape " + spec.Name);
            count += tensor.Dimensions.Aggregate(1UL, (a,b) => a*b);
        }
        Check.Equal(890344960UL, count, "163 neural parameter count");
        using var golden = Read(Path.Combine(references, "reference-v1"), "tokenizer-fixtures.json");
        using var mixed = Read(Path.Combine(references, "decoder-correction-v2"), "mixed-decode-fixtures.json");
        using var predictions = Read(Path.Combine(references, "reference-v1"), "predictions.json");
        string differentialPath = Path.Combine(references, "tokenizer", "source-differentials.json");
        VerifyIdentity(differentialPath, "d3234799246749a6615721ac654815b2885a9e944d9612f96bcb5ce88e35c272");
        using var differential = JsonDocument.Parse(File.ReadAllBytes(differentialPath));
        lease.WithConstants(static (constants, state) =>
        {
            foreach (string kind in new[] { "global", "local" })
            {
                Check.Equal(672 * 128, constants.Position("maomi.rope."+kind+".cos").Length, "position cos");
                Check.Equal(672 * 128, constants.Position("maomi.rope."+kind+".sin").Length, "position sin");
                Check.Equal(64, constants.Position("maomi.rope."+kind+".inv_freq").Length, "position frequency");
            }
            TokenizerTests(constants.Tokenizer, state.Golden, state.Mixed, state.Predictions);
            DifferentialTests(constants.Tokenizer, state.Differential);
        }, (Golden: golden.RootElement, Mixed: mixed.RootElement, Predictions: predictions.RootElement, Differential: differential.RootElement));
        PlamoConstants? captured = null;
        lease.WithConstants((constants, _) => captured = constants, 0);
        owner.Dispose();
        Check.Equal(owner.ControlledBytes, loader.Budget.ReservedBytes, "lease retains owned constants");
        Check.ThrowsEngine(EngineError.ModelClosing, () => owner.AcquireSessionLease(PlamoTranslationRuntime.Instance), "owner closing");
        lease.WithConstants(static (constants, _) => Check.Equal("Hello", constants.Tokenizer.Decode(constants.Tokenizer.Encode("Hello")), "live existing lease"), 0);
        lease.Dispose();
        Check.ThrowsEngine(EngineError.Disposed, () => lease.WithConstants(static (_,_) => {}, 0), "lease closed");
        Check.Equal(0L, loader.Budget.ReservedBytes, "final zero bytes");
        Check.Equal(0, loader.Budget.ActiveSessions, "final zero sessions");
        foreach (var field in typeof(PlamoConstants).GetFields(BindingFlags.NonPublic | BindingFlags.Instance)) Check.True(field.GetValue(captured) is null, "dispose releases " + field.Name);
        foreach (var field in typeof(PlamoProfile).GetFields(BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly)) Check.Equal(typeof(Dictionary<string,int>), field.FieldType, "small profile slot metadata");
        Console.WriteLine("PASS whole qualified model SHA/schema, model constants and owner/lease/final-zero lifetime");
        Admission(model, owner.ControlledBytes);
        Schemas(export, evidence);
        NumericPublicControls(export, references, evidence);
        Console.WriteLine("PASS Task2 foundation; neural inference and public session remain Task3");
    }

    private static void ConfigTests(string export, string references)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(export, "config.json"));
        PlamoProfile.ValidateConfig(bytes, default);
        var expected = JsonNode.Parse(bytes)!;
        byte[] compact = Encoding.UTF8.GetBytes(expected.ToJsonString());
        PlamoProfile.ValidateConfig(compact, default);
        void Reject(string text, string label) => Check.Throws<EngineException>(() => PlamoProfile.ValidateConfig(Encoding.UTF8.GetBytes(text), default), label);
        Reject("{\"extra\":0," + Encoding.UTF8.GetString(compact)[1..], "extra");
        Reject("{\"model_type\":\"plamo3\"," + Encoding.UTF8.GetString(compact)[1..], "duplicate");
        var changed = expected.DeepClone(); changed.AsObject().Remove("model_type"); Reject(changed.ToJsonString(), "missing");
        changed = expected.DeepClone(); changed["model_type"] = 3; Reject(changed.ToJsonString(), "type change");
        changed = expected.DeepClone(); changed["rms_norm_eps"] = 0; Reject(changed.ToJsonString(), "changed or extra value");
        string raw = Encoding.UTF8.GetString(compact);
        foreach (string tiny in new[] { "1e-100", "-1e-100", "1e-1000000000", "-1e-1000000000" })
        {
            // A known zero field is compared exactly: decimal underflow must never become zero.
            int at = raw.IndexOf(":0,", StringComparison.Ordinal);
            Check.True(at >= 0, "known zero field");
            Reject(raw[..(at+1)] + tiny + raw[(at+2)..], "nonzero underflow " + tiny);
        }
        int zero = raw.IndexOf(":0,", StringComparison.Ordinal);
        PlamoProfile.ValidateConfig(Encoding.UTF8.GetBytes(raw[..(zero+1)] + "-0e-1000000000" + raw[(zero+2)..]), default);
        int integer = raw.IndexOf(":1536,", StringComparison.Ordinal);
        Check.True(integer >= 0, "known integer");
        PlamoProfile.ValidateConfig(Encoding.UTF8.GetBytes(raw[..(integer+1)] + "153600e-2" + raw[(integer+5)..]), default);
        Reject(File.ReadAllText(Path.Combine(references, "qualification-addendum-v1", "derived-config.json")), "old incomplete config");
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        Check.Throws<OperationCanceledException>(() => PlamoProfile.ValidateConfig(bytes, canceled.Token), "config cancellation");
        Console.WriteLine("PASS closed companion semantic numbers, exact underflow, duplicates/types/extra/missing and old incomplete rejection");
    }

    private static ModelLoader Loader(string? digest = null, long capacity = 4L * 1024 * 1024 * 1024, int permits = 1) => new(new EngineOptions { MaxCpuConcurrency = permits, ExpectedModelSha256 = digest, MaxControlledBytes = capacity, CpuKernels=new(){Mode=ForceScalar?Maomi.LLM.Runtime.Execution.CpuKernelMode.Scalar:Maomi.LLM.Runtime.Execution.CpuKernelMode.Auto} }, adapters: new ModelAdapterRegistry(PlamoTranslationRuntime.Adapter));
    private static JsonDocument Read(string root, string name) => JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root,name)));
    private static string Text(JsonElement row, string key) => row.GetProperty(key).GetString()!;
    private static int[] Ids(JsonElement row, string key) => row.GetProperty(key).EnumerateArray().Select(x => x.GetInt32()).ToArray();
    private static void VerifyIdentity(string path, string digest) { using var file = File.OpenRead(path); Check.Equal(digest, Convert.ToHexStringLower(SHA256.HashData(file)), "file identity " + path); }
    private static void VerifyFile(string path, JsonElement identity) { Check.Equal(identity.GetProperty("bytes").GetInt64(), new FileInfo(path).Length, "file bytes"); VerifyIdentity(path, Text(identity,"sha256")); }
}
