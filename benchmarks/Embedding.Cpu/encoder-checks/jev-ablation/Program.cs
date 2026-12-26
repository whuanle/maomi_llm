using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

string name=args[0], mode=args[1], source=args[2];
string d=Path.Combine("G:/models/maomi-bench",name);
var loader = new ModelLoader(new() { MaxControlledBytes = 6L << 30, MaxCpuConcurrency = 1,
    CpuKernels = new() { AllowFp32Accumulation = true } },
    adapters: new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter, JevEmbedRuntime.Qwen3Adapter));
using var scheduler = loader.CpuScheduler;
using var process = Process.GetCurrentProcess();
var timer=Stopwatch.StartNew();
using (var model=loader.Load(Path.Combine(d,source=="safe"?"model.safetensors":"maomi/jevembed-f32.gguf")))
using (var session=model.CreateJevEmbedSession())
{
    double load=timer.Elapsed.TotalMilliseconds;
    using var writer=new StreamWriter(args[3]);
    foreach (var row in File.ReadLines("inputs.tsv"))
    {
        var fields=row.Split('\t');
        string text=Encoding.UTF8.GetString(Convert.FromBase64String(fields[2]));
        timer.Restart();
        var r=session.Run(text);
        double ms=timer.Elapsed.TotalMilliseconds;
        process.Refresh();
        long peak=process.PeakWorkingSet64;
        if (peak>6L<<30) throw new Exception("Peak working set too large");
        writer.WriteLine(JsonSerializer.Serialize(new {name,mode,source,group=fields[0],key=fields[1],ms,load,
            rss=process.WorkingSet64,peak,reserved=loader.Budget.ReservedBytes,n=r.TokenCount,vector=r.Vector}));
        writer.Flush();
        Console.WriteLine($"{name} {mode} {fields[0]} {r.TokenCount} {ms:F2}ms RSS {peak/(1<<20)} budget {loader.Budget.ReservedBytes/(1<<20)}");
    }
}
if (loader.Budget.ReservedBytes!=0 || loader.Budget.ActiveSessions!=0) throw new Exception("leak");
internal static class Trial
{
    internal static readonly string Mode=Environment.GetCommandLineArgs()[2];
}
