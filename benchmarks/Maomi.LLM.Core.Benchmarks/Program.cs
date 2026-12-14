using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

if (args.Length != 1) { Console.Error.WriteLine("Usage: Maomi.LLM.Core.Benchmarks output.json"); return 2; }
string output = Path.GetFullPath(args[0]);
string directory = Path.GetDirectoryName(output)!;
Directory.CreateDirectory(directory);
List<Measurement> measurements = [];
foreach (int count in new[] { 64, 1024, 4096, 16384 })
{
    string path = Path.Combine(directory, $"synthetic-{count}.gguf");
    WriteModel(path, count);
    var loader = new ModelLoader(adapters: new(new SyntheticAdapter()));
    foreach (string operation in new[] { "inspect", "load-dispose" })
    {
        void Run()
        {
            if (operation == "inspect")
            {
                var descriptor = loader.Inspect(path);
                if (descriptor.Capability.Compute != SupportStatus.Supported) throw new InvalidDataException("Synthetic model rejected.");
            }
            else { using var model = loader.Load(path); }
            if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0) throw new InvalidDataException("Resource leak.");
        }
        Run(); Run();
        double[] milliseconds = new double[7]; long[] allocations = new long[7];
        for (int i = 0; i < milliseconds.Length; i++)
        {
            long allocated = GC.GetAllocatedBytesForCurrentThread(), start = Stopwatch.GetTimestamp();
            Run();
            milliseconds[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            allocations[i] = GC.GetAllocatedBytesForCurrentThread() - allocated;
        }
        measurements.Add(new(count, operation, milliseconds, allocations, loader.Budget.HighWaterBytes, loader.Budget.ReservedBytes));
        Console.WriteLine($"{count} {operation}: median={milliseconds.Order().ElementAt(3):F3} ms; allocated={allocations.Order().ElementAt(3)} B; final={loader.Budget.ReservedBytes}");
    }
    loader.CpuScheduler.Dispose();
}
var report = new Report(RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
    Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default", measurements.ToArray());
File.WriteAllText(output, JsonSerializer.Serialize(report, BenchJsonContext.Default.Report));
return 0;

static void WriteModel(string path, int count)
{
    using var file = File.Create(path);
    using var writer = new BinaryWriter(file, Encoding.UTF8);
    void Text(string text) { byte[] bytes = Encoding.UTF8.GetBytes(text); writer.Write((ulong)bytes.Length); writer.Write(bytes); }
    writer.Write("GGUF"u8); writer.Write(3U); writer.Write((ulong)count); writer.Write(1UL);
    Text("general.architecture"); writer.Write(8U); Text("coreperf");
    for (int i = 0; i < count; i++) { Text($"weight{i}"); writer.Write(1U); writer.Write(8UL); writer.Write(0U); writer.Write((ulong)i * 32); }
    while (file.Position % 32 != 0) writer.Write((byte)0);
    writer.Write(new byte[count * 32]);
}

sealed class SyntheticProfile(IEnumerable<GgufTensorInfo> tensors) : ValidatedModelProfile(tensors, 0, 0);
sealed class SyntheticConstants : LoadedModelConstants { public override void Dispose() { } }
sealed class SyntheticAdapter() : ModelAdapter<SyntheticProfile, SyntheticConstants>("coreperf", 0, 1)
{
    protected override SyntheticProfile Validate(ModelValidationContext context, CancellationToken cancellationToken) => new(context.Document.Tensors.Reverse());
    protected override SyntheticConstants BuildConstants(SyntheticProfile profile, ModelLoadContext context, CancellationToken cancellationToken) => new();
}
sealed record Measurement(int TensorCount, string Operation, double[] Milliseconds, long[] AllocatedBytes, long ControlledHighWaterBytes, long FinalReservedBytes);
sealed record Report(string Runtime, string Os, string TieredCompilation, Measurement[] Measurements);
[JsonSerializable(typeof(Report))]
internal partial class BenchJsonContext : JsonSerializerContext;
