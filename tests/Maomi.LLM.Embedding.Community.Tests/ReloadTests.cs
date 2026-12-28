using System.Diagnostics;
using System.Runtime.CompilerServices;
using Maomi.LLM.Runtime;
using static Maomi.LLM.Embedding.Community.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Community.Tests;

internal static class ReloadTests
{
    internal const string Input = "How do I reset a password for this account?";

    internal static void Run(string root)
    {
        foreach (string id in new[] { "all-mpnet-base-v2", "nomic-embed-text-v1.5" })
        {
            var loader = Loader(id, Options(cpus: 1) with { CpuKernels = new() { AllowFp32Accumulation = true } });
            using var scheduler = loader.CpuScheduler;
            using var process = Process.GetCurrentProcess();
            float[]? expected = null;
            for (int cycle = 0; cycle < 3; cycle++)
            {
                var (vector, live, hot) = Encode(root, id, loader, process);
                expected ??= vector;
                Require(expected.AsSpan().SequenceEqual(vector), "Reload changed vector.");
                Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Reload leaked resources.");
                long after = GC.GetTotalMemory(true);
                process.Refresh();
                Console.WriteLine($"PASS reload {id} cycle={cycle} managedHot={live} managedAfter={after} rssHot={hot} rssAfter={process.WorkingSet64} reserved=0");
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (float[], long, long) Encode(string root, string id, ModelLoader loader, Process process)
    {
        using var model = loader.Load(Path.Combine(root, id));
        using var session = Sync(model, id);
        var output = session.Run(Input);
        Require(output.TokenCount >= 8, "Expected packed attention length.");
        long live = GC.GetTotalMemory(true);
        process.Refresh();
        return (output.Vector.ToArray(), live, process.WorkingSet64);
    }
}
