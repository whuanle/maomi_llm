using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using V4Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsRuntime;
using Q8 = Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsRuntime;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsRuntime;

namespace Maomi.LLM.JevOS.Tests;

internal static class ProfileTests
{
    internal static void Run(string? modelPath)
    {
        var root = modelPath is null ? "G:/models/maomi-bench" :
            Directory.GetParent(Path.GetFullPath(modelPath))!.Parent!.FullName;
        string q8 = Path.Combine(root, "jevos-v4", "jevos-v4-q8_0.gguf");
        string q4 = Path.Combine(root, "jevos-v4", "jevos-v4-q4_k_m.gguf");
        string v5 = Path.Combine(root, "jevos-v5", "jevos-v5-q8_0.gguf");
        CheckPackage(Q8.Adapter, Q8.CreateEngineOptions(), q8, (q4, "general.file_type"), (v5, "jev.prompt_version"));
        CheckPackage(V4Q4.Adapter, V4Q4.CreateEngineOptions(), q4, (q8, "general.file_type"), (v5, "jev.prompt_version"));
        CheckPackage(V5.Adapter, V5.CreateEngineOptions(), v5, (q8, "jev.prompt_version"), (q4, "jev.prompt_version"));
        Console.WriteLine("PASS three independent JevOS profiles and six cross-package refusals.");
    }

    private static void CheckPackage(ModelAdapter adapter, EngineOptions options, string own,
        params (string Path, string Field)[] rejected)
    {
        var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(adapter));
        using var scheduler = loader.CpuScheduler;
        foreach (var (path, field) in rejected) Reject(path, field);
        if (loader.Inspect(own).Capability.Compute != SupportStatus.Supported)
            throw new InvalidDataException($"Package rejected its own profile {own}.");
        using (loader.Load(own)) { }
        CheckReleased();

        void Reject(string path, string field)
        {
            var report = loader.Inspect(path).Capability;
            if (report.Compute == SupportStatus.Supported ||
                !report.Issues.Any(i => i.Code == EngineError.UnsupportedProfile && i.ObjectName == field))
                throw new InvalidDataException($"{own} advertised the wrong profile for {path}.");
            CheckReleased();
            try
            {
                using var unexpected = loader.Load(path);
                throw new InvalidDataException($"{own} loaded incompatible weights {path}.");
            }
            catch (EngineException error) when (error.Code == EngineError.UnsupportedProfile && error.ObjectName == field) { }
            CheckReleased();
        }

        void CheckReleased()
        {
            if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 ||
                scheduler.ActiveCompute != 0 || scheduler.QueuedOperations != 0)
                throw new InvalidDataException($"Resource leak testing {own}.");
        }
    }
}
