using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class Program
{
    internal static int Main(string[] args)
    {
        TestReport report = new(); string? output = null;
        try
        {
            var options=Parse(args);
            string root=Path.GetFullPath(options.GetValueOrDefault("--model-root","G:/models/maomi-bench"));
            string data=Path.GetFullPath(options.GetValueOrDefault("--data","G:/embed-lab"));
            string audit=Path.GetFullPath(options.GetValueOrDefault("--audit","artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json"));
            // Assign the writer only after rejecting immutable-input destinations, including on errors.
            if(options.TryGetValue("--json",out string? requestedOutput))
            {
                string candidate=Path.GetFullPath(requestedOutput),prefix=root.TrimEnd(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar)+Path.DirectorySeparatorChar;
                if(options.GetValueOrDefault("--suite") == "documents" && (Path.GetExtension(candidate).ToLowerInvariant() is ".tsv" or ".bin")) throw new ArgumentException("Document inputs cannot be used as report paths.");
                if(candidate.Equals(root,StringComparison.OrdinalIgnoreCase)||candidate.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)||candidate.Equals(audit,StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("--json must be outside the immutable model root and must not overwrite the tokenizer audit.");
                output=candidate;
            }
            string suite=options.GetValueOrDefault("--suite","smoke"), mode=options.GetValueOrDefault("--mode","auto"), profile=options.GetValueOrDefault("--profile","both");
            bool batch = suite is "batch" or "batch-gguf" or "batch-int8" or "batch-int8-gguf";
            bool mapped = suite is "mapped" or "mapped-gguf";
            if ((!batch && !mapped && suite is not ("tokenizer" or "tokenizer-load" or "models" or "smoke" or "long" or "all" or "documents" or "kernels")) ||
                mode is not ("auto" or "scalar" or "parallel" or "fma" or "packed") ||
                profile is not ("both" or "qwen2" or "qwen3")) throw new ArgumentException("Unsupported suite/mode/profile.");
            report.Suite=suite; report.RequestedMode=mode; report.Runtime=RuntimeInformation.FrameworkDescription; report.Os=RuntimeInformation.OSDescription; report.Architecture=RuntimeInformation.ProcessArchitecture.ToString();
            report.CoreHash=HashAssembly(typeof(ModelLoader)); report.PackageHash=HashAssembly(typeof(JevEmbedRuntime));
            report.ConcurrentEnvironment="Shared workstation; no isolated performance or latency claim. This is correctness validation, not timing.";
            if (suite is "smoke" or "models" or "all" or "kernels") Check(report, "folded-projection", ProjectionTests.Run);
            if (mode == "packed" && suite is "smoke" or "models" or "all" or "kernels")
            {
                Check(report, "packed-gqa", GqaTests.Run);
                Check(report, "wide-projection", WideProjectionTests.Run);
#if NET10_0_OR_GREATER
                if (Int8ProjectionTests.Supported)
                {
                    Check(report, "int8-quantization", Int8ProjectionTests.Quantization);
                    Check(report, "int8-projection", Int8ProjectionTests.Projection);
                    Check(report, "int8-validation", Int8ProjectionTests.Validation);
                }
#endif
            }
            foreach(var (id,spec) in new[] { ("jevembed-kalm-mini",JevEmbedSpec.Qwen2),("jevembed-qwen3-0.6b",JevEmbedSpec.Qwen3) })
            {
                if ((profile=="qwen2" && spec.IsQwen3) || (profile=="qwen3" && !spec.IsQwen3)) continue;
                string folder=Assets.Child(root,id);
                if (batch) BatchTests.Run(folder,spec,mode,report);
                if (mapped) MappedTests.Run(folder,spec,mode,report);
                if (suite == "documents") DocumentTests.Run(folder,spec,mode,data,report);
                if (suite is "tokenizer-load" or "all") TokenizerLoadTests.Run(folder,spec,report);
                if (suite is "tokenizer" or "all") TokenTests.Run(folder,spec,audit,report);
                if (suite is "models" or "smoke" or "long" or "all") ModelTests.Run(folder,spec,mode,suite,options.GetValueOrDefault("--case"),report);
            }
        }
        catch(Exception ex) { report.Results.Add(new() { Name="harness",Passed=false,Error=ex.ToString() }); Console.Error.WriteLine(ex); }
        report.Failed=report.Results.Count(r=>!r.Passed); report.Passed=report.Results.Count-report.Failed;
        if (output is not null) { string path=Path.GetFullPath(output); Directory.CreateDirectory(Path.GetDirectoryName(path)!); File.WriteAllText(path,JsonSerializer.Serialize(report,ReportJson.Default.TestReport)); }
        Console.WriteLine($"Tests: {report.Results.Count}, passed: {report.Passed}, failed: {report.Failed}"); return report.Failed==0?0:1;
    }
    private static Dictionary<string,string> Parse(string[] args)
    {
        Dictionary<string,string> result=new(StringComparer.Ordinal);
        for(int i=0;i<args.Length;i+=2)
        { if (args[i] is not ("--model-root" or "--audit" or "--suite" or "--mode" or "--json" or "--profile" or "--case" or "--data") || i+1>=args.Length || !result.TryAdd(args[i],args[i+1])) throw new ArgumentException("Invalid, missing or duplicate argument."); }
        return result;
    }
    private static string HashAssembly(Type t)
    {
        string path=Path.Combine(AppContext.BaseDirectory,t.Assembly.GetName().Name+".dll");
        bool external=File.Exists(path); if(!external) path=Environment.ProcessPath??throw new InvalidOperationException("No binary path for hash.");
        using var stream=File.OpenRead(path); return (external?"dll:":"native-image:")+Convert.ToHexStringLower(SHA256.HashData(stream));
    }
    internal static void Check(TestReport report,string name,Action action)
    {
        try { action(); report.Results.Add(new() { Name=name,Passed=true }); Console.WriteLine("PASS "+name); }
        catch(Exception ex) { report.Results.Add(new() { Name=name,Passed=false,Error=ex.ToString() }); Console.Error.WriteLine("FAIL "+name+": "+ex.Message); }
    }
    internal static void Require(bool condition,string message) { if(!condition) throw new InvalidOperationException(message); }
    internal static void Throws<T>(Action action) where T:Exception { try { action(); } catch(T) { return; } throw new InvalidOperationException("Expected "+typeof(T).Name); }
    internal static void Engine(EngineError error,Action action) { try { action(); } catch(EngineException ex) when(ex.Code==error) { return; } throw new InvalidOperationException("Expected engine error "+error); }
    internal static string Arithmetic(ModelLoader loader) =>
        (loader.Kernels.UsesFp32Fma ? "FP32 GQA at 32+ tokens, otherwise FP64 attention, tiled down and Qwen3 output/gate at 128+ except Qwen3 final layer, SIMD SiLU" : "FP64 attention") +
        "; RMS of FP32 squares with FP64 sum, FP32 RoPE/SiLU, twice L2.";
    internal static EngineOptions Options(string mode) => new()
    {
        MaxControlledBytes = 4L * 1024 * 1024 * 1024, MaxSessions = 4,
        MaxCpuConcurrency = mode is "parallel" or "packed" ? 4 : 1,
        CpuKernels = new()
        {
            Mode = mode == "scalar" ? CpuKernelMode.Scalar : CpuKernelMode.Auto,
            AllowFp32Accumulation = mode == "packed",
            Fma = mode is "fma" or "packed" ? FmaMode.Required : FmaMode.Disabled
        }
    };
    internal static ModelLoader Loader(string mode) => new(Options(mode),adapters:new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter,JevEmbedRuntime.Qwen3Adapter));
}

internal sealed class TestReport
{
    public string Suite { get; set; }="";
    public string RequestedMode { get; set; }="";
    public string Runtime { get; set; }="";
    public string Os { get; set; }="";
    public string Architecture { get; set; }="";
    public string CoreHash { get; set; }="";
    public string PackageHash { get; set; }="";
    public string ConcurrentEnvironment { get; set; }="";
    public int Passed { get; set; }
    public int Failed { get; set; }
    public List<TestResult> Results { get; set; }=[];
    public List<ModelRun> Models { get; set; }=[];
    public List<Metric> Metrics { get; set; }=[];
}
internal sealed class TestResult { public string Name { get; set; }=""; public bool Passed { get; set; } public string? Error { get; set; } }
internal sealed class ModelRun { public string Profile { get; set; }=""; public string ModelHash { get; set; }=""; public string ReferenceHash { get; set; }=""; public string ActualGemm { get; set; }=""; public string Arithmetic { get; set; }=""; public int SchedulerConcurrency { get; set; }=1; }
internal sealed class Metric { public string Name { get; set; }=""; public double MaxAbs { get; set; } public double Rms { get; set; } public double Cosine { get; set; }=1; public double Norm { get; set; } }
[JsonSourceGenerationOptions(WriteIndented=true)]
[JsonSerializable(typeof(TestReport))]
internal sealed partial class ReportJson:JsonSerializerContext;
