using System.Diagnostics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianBenchmarks
{
    public static void Run(string root)
    {
        Console.WriteLine("precision,case,source,step,sample,ms,allocated,workspace,ids");
        foreach (var precision in new[] { "f16", "f32", "q8_0" })
        {
            var loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30 },
                adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
            using var scheduler = loader.CpuScheduler;
            string file = $"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf";
            using (var model = loader.Load(Path.Combine(root, file)))
            using (var session = model.CreateMarianTranslationSession(new() { MaxNewTokens = 12 }))
            {
                int workspace = new MarianTranslationProgram(model).WorkspaceBytes;
                Measure(session, precision, workspace, "short", "Hello, world!");
                Measure(session, precision, workspace, "tcp", "The server uses TCP port 8080.");
                Measure(session, precision, workspace, "repeat", string.Join(' ', Enumerable.Repeat("hello", 62)));
            }
            if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
                throw new InvalidOperationException($"Resources retained by Marian {precision}.");
        }
    }

    private static void Measure(MarianTranslationSession session, string precision, int workspace, string name, string text)
    {
        int[] ids = session.Run(text).TokenIds.ToArray();
        for (int i = 1; i <= 3; i++)
        {
            long allocated = GC.GetTotalAllocatedBytes(true);
            long start = Stopwatch.GetTimestamp();
            var result = session.Run(text);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            long bytes = GC.GetTotalAllocatedBytes(true) - allocated;
            if (!result.TokenIds.SequenceEqual(ids)) throw new InvalidDataException(name);
            Console.WriteLine($"{precision},{name},{result.SourceTokenCount},{result.GeneratedTokenCount}," +
                $"{i},{ms:F3},{bytes},{workspace},{string.Join(" ", ids)}");
        }
    }
}
