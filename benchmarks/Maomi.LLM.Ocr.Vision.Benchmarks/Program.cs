using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

if (args.Length is not (1 or 3 or 4))
    throw new ArgumentException("Expected MODEL_DIR [CASES_DIR LLAMA_SERVER [standard|edge|edge4|page|page-standard]]");
var dir = Path.GetFullPath(args[0]);
using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "manifest.json")));
var root = manifest.RootElement;
var pair = new[] { "language", "vision" }.Select(role =>
{
    var item = root.GetProperty("artifacts").GetProperty(role);
    var name = item.GetProperty("file").GetString()!;
    if (Path.GetFileName(name) != name || !name.EndsWith(".gguf", StringComparison.Ordinal))
        throw new InvalidDataException(name);
    var path = Path.Combine(dir, name);
    if (new FileInfo(path).Length != item.GetProperty("bytes").GetInt64())
        throw new InvalidDataException(path);
    return new Weight(path, item.GetProperty("architecture").GetString()!,
        item.GetProperty("sha256").GetString()!, item.GetProperty("elements").GetUInt64());
}).ToArray();
var options = new EngineOptions
{
    MaxControlledBytes = 2L << 30,
    GgufReadLimits = new() { MaxMetadataBytes = 256L << 20 }
};
var summary = new List<object>();

foreach (var weight in pair)
{
    var adapter = new ProbeAdapter(weight);
    var loader = new ModelLoader(options with { ExpectedModelSha256 = weight.Sha256 },
        adapters: new ModelAdapterRegistry(adapter));
    using var scheduler = loader.CpuScheduler;
    var timer = Stopwatch.StartNew();
    using var model = loader.Load(weight.Path);
    timer.Stop();
    summary.Add(new { file = Path.GetFileName(weight.Path), weight.Sha256,
        model.Descriptor.Architecture, tensors = model.Descriptor.Tensors.Count,
        model.MappedFileBytes, model.Descriptor.WeightBytes, loadMs = timer.Elapsed.TotalMilliseconds });
}

using var process = Process.GetCurrentProcess();
var peakMiB = process.PeakWorkingSet64 / 1048576.0;
var plain = new ModelLoader(options);
using var plainScheduler = plain.CpuScheduler;
var unregistered = pair.Select(weight =>
{
    try { using var unused = plain.Load(weight.Path); return "Loaded"; }
    catch (EngineException e) { return e.Code.ToString(); }
}).ToArray();
Console.WriteLine(JsonSerializer.Serialize(new { model = Path.GetFileName(dir),
    runtime = Environment.Version.ToString(), cores = Environment.ProcessorCount,
    avx2 = Avx2.IsSupported, probe = summary, peakMiB, unregistered }));
if (args.Length >= 3)
{
    var prompt = root.TryGetProperty("prompt", out var value) ? value.GetString()! :
        root.GetProperty("eval").GetProperty("quantized").GetProperty("prompt").GetString()!;
    await ExternalOcr.Measure(pair, prompt, args[1], args[2], args.Length == 4 ? args[3] : "standard");
}

internal record Weight(string Path, string Architecture, string Sha256, ulong Elements);

// Benchmark-only profile. The sole operation is a bounded read at both ends of
// every tensor, after ModelLoader verified the full digest on its own handle.
internal sealed class ProbeProfile(GgufDocument document)
    : ValidatedModelProfile(document.Tensors, 64, 0);

internal sealed class ProbeAdapter(Weight expected)
    : ModelAdapter<ProbeProfile, ProbeConstants>(expected.Architecture, 1 << 20, 1)
{
    protected override ProbeProfile Validate(ModelValidationContext context, CancellationToken token)
    {
        var document = context.Document;
        if (!document.HasCompleteTensorRanges || document.Tensors.Count == 0 ||
            document.Tensors.Aggregate(0UL, (n, t) => checked(n + t.ElementCount)) != expected.Elements)
            throw new InvalidDataException(expected.Path);
        return new ProbeProfile(document);
    }

    protected override ProbeConstants BuildConstants(ProbeProfile profile, ModelLoadContext context, CancellationToken token)
    {
        var result = new ProbeConstants();
        for (int i = 0; i < profile.Tensors.Count; i++)
        {
            token.ThrowIfCancellationRequested();
            long last = checked((long)profile.Tensors[i].ByteLength!.Value - 1);
            context.WithTensorBytes(i, 0, 1, static (bytes, c) => c.Sum += bytes[0], result);
            context.WithTensorBytes(i, last, 1, static (bytes, c) => c.Sum += bytes[0], result);
        }
        return result;
    }
}

internal sealed class ProbeConstants : LoadedModelConstants
{
    public long Sum;
    public override void Dispose() { }
}
