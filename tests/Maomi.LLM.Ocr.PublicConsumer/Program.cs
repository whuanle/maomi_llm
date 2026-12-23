using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

try
{
    if (args.Length == 3 && args[0] == "--inspect")
    {
        Inspect(args[1], true); Inspect(args[2], false); return 0;
    }
    if (args.Length != 4 || args[0] != "--model" || args[2] != "--fixtures")
        throw new ArgumentException("Usage: --model path --fixtures tests/fixtures/real-models/ocr; or --inspect contracts.dll family.dll");
    string modelPath = Path.GetFullPath(args[1]), fixtures = Path.GetFullPath(args[3]);
    if (Hash(modelPath) != "746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7")
        throw new InvalidDataException("Original PP4 model SHA changed.");
    if (Hash(Path.Combine(fixtures, "manifest.json")) != "790c1d345f788b1fe964c48f41db0781af95bbb6711581450e7e788411174b15")
        throw new InvalidDataException("Original OCR fixtures changed.");
    byte[] raw = File.ReadAllBytes(Path.Combine(fixtures, "pixels/line-0.gray8"));
    if (Convert.ToHexStringLower(SHA256.HashData(raw)) != "cff0772a1c6f583bc9075d30516f9547c2d7fce8def7f2b94f64f551feba48f3")
        throw new InvalidDataException("Raw line pixels changed.");
    Check(typeof(ImageView).Assembly.GetName().Name == "Maomi.LLM.Runtime.Ocr", "Image contract belongs to a family.");
    Check(typeof(PpOcrV4RecSession).Assembly.GetName().Name == "Maomi.LLM.Runtime.Ocr.PpOcrV4", "Session is not in PP4.");
    int[] ids = [1]; float[] probabilities = [.9f];
    var owned = OcrRecResult.Create("A", .9f, ids, probabilities);
    ids[0] = 8; probabilities[0] = 0;
    Check(owned.CharacterIds[0] == 1 && owned.Probabilities[0] == .9f, "Result retained mutable caller buffers.");
    Expect<ArgumentException>(() => OcrRecResult.Create("A", .9f, [1], []));
    Expect<ArgumentOutOfRangeException>(() => OcrRecResult.Create("A", float.NaN, [1], [.9f]));
    Expect<ArgumentOutOfRangeException>(() => OcrRecResult.Create("A", .9f, [-1], [.9f]));
    Expect<ArgumentOutOfRangeException>(() => OcrRecResult.Create("A", .9f, [1], [float.NaN]));
    Expect<NotSupportedException>(() => ((IList<int>)owned.CharacterIds)[0] = 2);
    OcrInferenceConsumer.Run(modelPath, fixtures).GetAwaiter().GetResult();

    var loader = new ModelLoader(new() { MaxControlledBytes = 256 * 1024 * 1024 }, adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
    try
    {
        using var model = loader.Load(modelPath);
        var image = new ImageView(raw, 236, 64, 239, ImagePixelFormat.Gray8);
        image.Validate();
        OcrRecResult retained;
        using (IOcrRecognitionSession session = model.CreatePpOcrV4RecSession())
        {
            bool cancelled = false;
            try { _ = session.Run(in image, new CancellationToken(true)); }
            catch (OperationCanceledException) { cancelled = true; }
            Check(cancelled, "Public cancellation did not propagate.");
            retained = session.Run(in image);
            Check(retained.Text == "猫咪智能助手", "Public recognition changed.");
            model.Dispose();
            bool refused = false;
            try { using var wrong = model.CreatePpOcrV4RecSession(); }
            catch (EngineException error) when (error.Code == EngineError.ModelClosing) { refused = true; }
            Check(refused && session.Run(in image).Text == retained.Text, "Closing model broke its existing session.");
        }
        Check(retained.Text == "猫咪智能助手" && retained.CharacterIds.Count == 6, "Retained result changed after disposal.");
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Public consumer leaked.");
        var report = new ConsumerReport("PASS", retained.Text, loader.Kernels.Mode.ToString(),
            loader.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2 ? "AVX2 pointwise + scalar" : "Scalar", 0, 0, 0,
            typeof(ImageView).Assembly.GetName().Name!, typeof(PpOcrV4RecSession).Assembly.GetName().Name!);
        Console.WriteLine(JsonSerializer.Serialize(report, ConsumerJsonContext.Default.ConsumerReport));
    }
    finally { loader.CpuScheduler.Dispose(); }
    return 0;
}
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or EngineException)
{ Console.Error.WriteLine(error.Message); return 2; }

static void Check(bool value, string message) { if (!value) throw new InvalidDataException(message); }
static string Hash(string path) { using var stream = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
static void Expect<T>(Action action) where T : Exception
{ try { action(); } catch (T) { return; } throw new InvalidDataException($"Expected {typeof(T).Name}."); }
static void Inspect(string path, bool contracts)
{
    using var stream = File.OpenRead(path); using PEReader pe = new(stream);
    var metadata = pe.GetMetadataReader();
    string assembly = metadata.GetString(metadata.GetAssemblyDefinition().Name);
    var references = metadata.AssemblyReferences.Select(h => metadata.GetString(metadata.GetAssemblyReference(h).Name)).ToArray();
    var definitions = metadata.TypeDefinitions.Select(h => metadata.GetTypeDefinition(h)).ToArray();
    var names = definitions.Select(t => metadata.GetString(t.Name)).ToArray();
    Check(assembly == (contracts ? "Maomi.LLM.Runtime.Ocr" : "Maomi.LLM.Runtime.Ocr.PpOcrV4"), "Wrong assembly inspected.");
    if (contracts)
    {
        Check(!references.Any(n => n.StartsWith("Maomi.LLM.Runtime.Ocr.", StringComparison.Ordinal)), "Contracts reference a family.");
        Check(!references.Contains("Maomi.LLM.Image"), "Contracts reference the native image implementation.");
        Check(names.All(n => !n.Contains("Adapter", StringComparison.Ordinal) && !n.Contains("Graph", StringComparison.Ordinal) && !n.Contains("Ctc", StringComparison.Ordinal) && !n.Contains("Preprocessor", StringComparison.Ordinal)), "Algorithm leaked into contracts.");
        var publicNames = definitions.Where(t => (t.Attributes & TypeAttributes.VisibilityMask) == TypeAttributes.Public).Select(t => metadata.GetString(t.Name)).Order(StringComparer.Ordinal).ToArray();
        Check(publicNames.SequenceEqual(new[] { "IOcrRecognitionSession", "ImagePixelFormat", "ImageView", "OcrRecResult" }), "Unexpected public OCR contract surface.");
        Check(metadata.ManifestResources.Count == 0, "Contracts embed model resources.");
    }
    else
    {
        Check(references.Where(n => n.StartsWith("Maomi.LLM.", StringComparison.Ordinal)).Order(StringComparer.Ordinal).SequenceEqual(new[] { "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Ocr", "Maomi.LLM.Runtime.Ocr.PaddleCtc" }), "Unexpected PP4 dependency.");
        Check(!names.Contains("FixedGraphExecutor") && !names.Contains("CtcDecoder"), "Duplicate Paddle implementation in PP4.");
        Check(names.Contains("FixedGraphPlanProfile") && names.Contains("PpOcrV4RecSession"), "PP4 implementation is missing.");
    }
    Console.WriteLine($"PASS metadata boundary {assembly}");
}

internal sealed record ConsumerReport(string Status, string Text, string PreparedDispatch, string ActualArithmetic,
    long ReservedAfterDispose, int ActiveSessionsAfterDispose, int ActiveComputeAfterDispose, string ContractsAssembly, string FamilyAssembly);
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(ConsumerReport))]
internal partial class ConsumerJsonContext : JsonSerializerContext;
