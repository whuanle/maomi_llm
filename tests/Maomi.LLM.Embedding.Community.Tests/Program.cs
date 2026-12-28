using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using static Maomi.LLM.Embedding.Community.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Community.Tests;

internal static class Program
{
    private static int Main(string[] args)
    {
        try
        {
            if (args.Length % 2 != 0) throw new ArgumentException("Expected --root, --reference, --json and optional --suite values.");
            Dictionary<string, string> flags = new(StringComparer.Ordinal);
            for (int i = 0; i < args.Length; i += 2)
                if (args[i] is not ("--root" or "--reference" or "--json" or "--suite" or "--mode" or "--fma" or "--packed") || !flags.TryAdd(args[i], args[i + 1])) throw new ArgumentException("Unknown or duplicate flag.");
            string root = Path.GetFullPath(flags["--root"]), reference = Path.GetFullPath(flags["--reference"]), json = Path.GetFullPath(flags["--json"]);
            string suite = flags.GetValueOrDefault("--suite", "all");
            if (suite is not ("all" or "quality" or "lifecycle" or "tokenizer")) throw new ArgumentException("Unknown suite.");
            CpuKernelMode[] modes = flags.GetValueOrDefault("--mode", "both") switch
            { "both" => [CpuKernelMode.Scalar, CpuKernelMode.Auto], "scalar" => [CpuKernelMode.Scalar], "auto" => [CpuKernelMode.Auto], _ => throw new ArgumentException("Unknown mode.") };
            FmaMode fma = flags.GetValueOrDefault("--fma", "disabled") switch
            { "disabled" => FmaMode.Disabled, "auto" => FmaMode.Auto, "required" => FmaMode.Required, _ => throw new ArgumentException("Unknown FMA policy.") };
            bool packed = bool.Parse(flags.GetValueOrDefault("--packed", "false"));
            List<QualityReport> reports = [];
            if(suite is "all" or "tokenizer") TokenizerTests.Run(root,Path.Combine(Path.GetDirectoryName(reference)!,"tokenizers"));
            if (suite is "all" or "quality")
                foreach (string id in Models)
                {
                    string file = Path.Combine(reference, id + ".json");
                    Require(new FileInfo(file).Length <= 8 * 1024 * 1024, "Reference too large.");
                    var data = JsonSerializer.Deserialize(File.ReadAllText(file), ReferenceJson.Default.ReferenceData) ?? throw new InvalidDataException("Empty reference.");
                    Require(data.Model.Id == id && data.Records.Length == 29 && data.FixedQualityFloor == .75, "Reference model/count/quality contract.");
                    VerifySources(root, data);
                    foreach (var mode in modes) reports.Add(Quality(root, id, data, mode, fma, packed));
                }
            if (suite is "all" or "lifecycle")
            {
                foreach (string id in Models) LifecycleTests.Run(root, id, packed);
                if (packed) ReloadTests.Run(root);
                LifecycleTests.Mixed(root);
                NegativeTests.Run(root);
            }
            Directory.CreateDirectory(Path.GetDirectoryName(json)!);
            File.WriteAllText(json, JsonSerializer.Serialize(reports.ToArray(), ReferenceJson.Default.QualityReportArray));
            Console.WriteLine($"PASS embedding families suite={suite} quality_runs={reports.Count} dynamic_code={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine($"FAIL {error}"); return 1; }
    }
    private static void VerifySources(string root, ReferenceData reference)
    {
        foreach (var asset in reference.Model.Files)
        {
            Require(!Path.IsPathRooted(asset.Path) && !asset.Path.Split('/', '\\').Any(x => x is ".." or "."), "Invalid reference source path.");
            string path = Path.Combine(root, reference.Model.Id, asset.Path);
            Require(new FileInfo(path).Length == asset.Bytes, "Source length: " + path);
            using var stream = File.OpenRead(path);
            Require(Convert.ToHexStringLower(SHA256.HashData(stream)) == asset.Sha256, "Source SHA256: " + path);
        }
    }
    private static QualityReport Quality(string root, string id, ReferenceData data, CpuKernelMode mode, FmaMode fma, bool packed)
    {
        var loader = Loader(id, Options(mode) with { CpuKernels = new() { Mode = mode, Fma = fma, AllowFp32Accumulation = packed } });
        double maxError = 0, minCos = 1;
        var observer = new OracleObserver();
        Dictionary<string, EmbeddingResult> results = new(StringComparer.Ordinal);
        using (var model = loader.Load(Path.Combine(root, id)))
        {
            Require(model.Descriptor.ValidatedProfile is EncoderProfile p && p.Definition.HiddenSize == data.Dimensions && p.Definition.Layers == data.Layers, "Frozen dimensions.");
            var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 1, MaxSessions = 3, MaxTerminalRecords = 2 });
            try
            {
                foreach (var role in Enum.GetValues<EncoderTextRole>())
                {
                    var session = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, new() { Role = role }, observer));
                    try
                    {
                        foreach (var item in data.Records.Where(x => x.Role == role.ToString()))
                        {
                            observer.Expected = item;
                            var handle = session.Submit(item.Text);
                            // Full 512-token scalar F16 is intentionally retained in this matrix.
                            // This is a harness watchdog, separate from the tested one-second task deadline.
                            var result = handle.Completion.WaitAsync(TimeSpan.FromMinutes(3)).GetAwaiter().GetResult();
                            Require(result.Status == InferenceTaskStatus.Completed && result.Output is not null, $"{id}/{mode}/{item.Key}: {result.Error}");
                            var output = result.Output!;
                            Require(output.Vector.Count == data.Dimensions && output.TokenCount == item.Ids.Length && output.Truncated == item.Truncated, "Result shape/token/truncation.");
                            double error = output.Vector.Select((v, i) => Math.Abs((double)v - item.Vector[i])).Max();
                            double cosine = Cosine(output.Vector, item.Vector);
                            Require(error <= 1e-4 && cosine >= .99999, $"{id}/{mode}/{item.Key} max_abs={error:R} cosine={cosine:R}");
                            Require(Math.Abs(output.Vector.Sum(x => (double)x * x) - 1) <= 1e-5, "L2 norm.");
                            Require(handle.TaskId.Value != Guid.Empty && handle.Snapshot.ModelInstanceId == model.InstanceId && session.Snapshot.CachedTokenCount == 0, "Task/lease identity or unexpected KV.");
                            maxError = Math.Max(maxError, error); minCos = Math.Min(minCos, cosine); results.Add(item.Key, output);
                        }
                    }
                    finally { Join(session.DisposeAsync()); }
                }
            }
            finally { Join(runtime.DisposeAsync()); }
            if (Family(id) == "granite")
            {
                // A diagnostic observer asks for all rows. The regular CLS path
                // should publish the same vector even for a clipped local window.
                foreach (var item in data.Records.OrderByDescending(x => x.Ids.Length).Take(2))
                {
                    using var session = Sync(model, id, new() { Role = Enum.Parse<EncoderTextRole>(item.Role) });
                    var actual = session.Run(item.Text);
                    Require(actual.Vector.SequenceEqual(results[item.Key].Vector), "Granite CLS shortcut changed the result.");
                }
            }
        }
        int hits = 0;
        for (int i = 0; i < 8; i++)
        {
            var query = results[$"query-{i}"].Vector;
            var ranking = Enumerable.Range(0, 8).OrderByDescending(j => Cosine(query, results[$"doc-{j}"].Vector)).ThenBy(j => j).ToArray();
            Require(ranking.SequenceEqual(data.RetrievalRankings[i]), $"Independent complete ranking mismatch: {id}/{mode}/query{i}");
            if (ranking[0] == i) hits++;
        }
        Require(hits / 8.0 == data.RetrievalRecallAt1 && hits / 8.0 >= .75, "Fixed retrieval smoke-test quality gate.");
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Quality final ledger.");
        loader.CpuScheduler.Dispose();
        Console.WriteLine($"PASS quality {id} requested={mode} actual={loader.Kernels.Mode}/FMA={loader.Kernels.UsesFma} packed={loader.Kernels.UsesFp32Fma} records={results.Count} dims={data.Dimensions} max_abs={maxError:R} min_cos={minCos:R} hidden_sample_max={observer.Maximum:R} Recall@1={hits}/8 resources=0");
        return new() { Model = id, RequestedMode = mode.ToString(), ActualMode = loader.Kernels.Mode.ToString(), Fma = loader.Kernels.UsesFma, Packed = loader.Kernels.UsesFp32Fma,
            Records = results.Count, Dimensions = data.Dimensions, MaximumComponentError = maxError, MinimumCosine = minCos,
            MaximumHiddenSampleError = observer.Maximum, RecallAt1 = hits / 8.0, FinalReservedBytes = loader.Budget.ReservedBytes,
            FinalSessions = loader.Budget.ActiveSessions, DynamicCode = System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported };
    }
    private sealed class OracleObserver : IEncoderObserver
    {
        internal ReferenceRecord Expected = null!;
        internal double Maximum;
        public void Tokens(ReadOnlySpan<int> ids, bool truncated) => Require(ids.SequenceEqual(Expected.Ids) && truncated == Expected.Truncated, "Independent tokenizer golden mismatch: " + Expected.Key);
        public void Hidden(int layer, ReadOnlySpan<float> values, int tokens, int width)
        {
            var expected = Expected.Hidden.Single(x => x.Layer == layer);
            Require(tokens == Expected.Ids.Length, "Hidden token shape.");
            for (int i = 0; i < expected.Indices.Length; i++)
            {
                double error = Math.Abs((double)values[expected.Indices[i]] - expected.Values[i]);
                Require(double.IsFinite(error) && error <= .001, $"Hidden sample mismatch {Expected.Key}/layer{layer}/index{expected.Indices[i]}: {error:R}");
                Maximum = Math.Max(Maximum, error);
            }
        }
    }
}
