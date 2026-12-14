#:property PublishAot=false
#:project ../../src/Maomi.LLM.Runtime.Embedding.MiniLM/Maomi.LLM.Runtime.Embedding.MiniLM.csproj
#:project ../../src/Maomi.LLM.Runtime.Decision.VerdictSmall/Maomi.LLM.Runtime.Decision.VerdictSmall.csproj
#:project ../../src/Maomi.LLM.Runtime.Decision.WattFlash/Maomi.LLM.Runtime.Decision.WattFlash.csproj
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
const string evidence = "The train from London arrives at noon. The next train leaves for Paris at three in the afternoon.";
const string question = "Does the train from London arrive at noon?";
var request = DecisionRequest.Choose(evidence, question, [new("No"), new("Yes")]);
Console.WriteLine("profile,reference,variant,cosine,max_abs,reference_label,variant_label,reference_yes,variant_yes");
var original = Embed("artifacts/models/embedding/model.safetensors");
foreach (var type in new[] { "f32", "f16", "q8_0" })
{
    var current = Embed(Path.Combine(args[0], "minilm-l6-v2", $"minilm-l6-v2-{type}.gguf"));
    if (current.Length != original.Length) throw new InvalidDataException("Vector size differs");
    double Dot(float[] a, float[] b) => a.Zip(b, (x,y) => (double)x * y).Sum();
    double cosine = Dot(original, current) / Math.Sqrt(Dot(original, original) * Dot(current, current));
    double max = original.Zip(current, (x,y) => Math.Abs((double)x - y)).Max();
    Console.WriteLine($"MiniLM,safetensors,gguf-{type},{cosine:R},{max:R},,,,");
}
foreach (string name in new[] { "verdict-small", "watt-flash-0.1" })
{
    bool watt = name.StartsWith("watt", StringComparison.Ordinal);
    DecisionAnswer Predict(string file)
    {
        var loader = new ModelLoader(watt ? WattFlashRuntime.CreateEngineOptions() : VerdictSmallRuntime.CreateEngineOptions(),
            adapters: new ModelAdapterRegistry(watt ? WattFlashRuntime.Adapter : VerdictSmallRuntime.Adapter));
        using var cpu = loader.CpuScheduler;
        using var model = loader.Load(Path.Combine(args[0], name, file));
        using var session = watt ? model.CreateWattFlashSession() : model.CreateVerdictSmallSession();
        return session.Run(request).Answers[0];
    }
    var a = Predict("model.safetensors");
    var b = Predict(name + "-maomi-f32.gguf");
    double max = a.Logits.Zip(b.Logits, (x,y) => Math.Abs((double)x-y)).Max();
    Console.WriteLine($"{name},safetensors,gguf-f32,,{max:R},{a.Label},{b.Label},{a.Probabilities[1]:R},{b.Probabilities[1]:R}");
}

static float[] Embed(string file)
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 1L << 30 }, adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));
    using var cpu = loader.CpuScheduler;
    using var model = loader.Load(file);
    using var session = model.CreateMiniLmEmbeddingSession();
    return session.Run(evidence).Vector.ToArray();
}
