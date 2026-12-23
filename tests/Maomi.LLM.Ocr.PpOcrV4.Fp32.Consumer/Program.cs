using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;
#if CHECK_LEGACY
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
#endif

if (args.Length != 2)
    throw new ArgumentException("Expected rec-f32.gguf and the tests/fixtures/real-models/ocr directory.");
string path = args[0], fixtures = args[1];
using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(fixtures, "manifest.json")));
var cancelled = new CancellationToken(true);
try
{
    using var unexpected = PpOcrV4Fp32Runtime.Load(path, cancelled);
    throw new InvalidDataException("Cancelled load succeeded.");
}
catch (OperationCanceledException) { }

using var direct = PpOcrV4Fp32Runtime.Load(path);
#if CHECK_LEGACY
using var legacy = PpOcrV4Runtime.LoadFp32(path);
#endif
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 128L << 20,
    MaxSessions = 2,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new(PpOcrV4Fp32Runtime.Adapter));
using var scheduler = loader.CpuScheduler;
#if CHECK_LEGACY
KernelChecks.Run(loader.Kernels);
var otherLoader = new ModelLoader(new() { MaxControlledBytes = 128L << 20 }, adapters: new(PpOcrV4Runtime.Adapter));
using (otherLoader.CpuScheduler)
using (var other = otherLoader.Load(path))
{
    try
    {
        using var unexpected = PpOcrV4Fp32Runtime.CreateProbabilitySession(other);
        throw new InvalidDataException("Accepted a model from the original v4 adapter.");
    }
    catch (EngineException error) when (error.Code == EngineError.UnsupportedProfile) { }
}
#if NET9_0_OR_GREATER
if (loader.Kernels.UsesFp32Fma)
{
    var rng = new Random(3849);
    var logits = new float[40 * 6625];
    var reference = new float[logits.Length];
    for (int i = 0; i < logits.Length; i++) logits[i] = rng.NextSingle() * 22 - 17;
    // Ties, extreme gaps, underflow and a scalar tail where the two subtractions round differently.
    logits.AsSpan(0, 6625).Fill(-1000);
    logits[0] = logits[1] = 0.812345f;
    logits[6624] = -3.71f;
    logits[6625] = float.MinValue;
    logits[13249] = float.MaxValue;
    loader.Kernels.Softmax(logits, [1, 40, 6625], reference, 2);
    PpOcrV4ProbabilitySession.Normalize(logits, new byte[6624 * sizeof(double)], default);
    SameBits(reference, logits);
}
#endif
#endif
int checkedLines = 0;
var input = new float[PpOcrV4ProbabilitySession.InputElements];
var output = new float[PpOcrV4ProbabilitySession.OutputElements];
var pixels = new byte[input.Length];
using (var model = loader.Load(path))
using (var session = PpOcrV4Fp32Runtime.Module.CreateRecognitionSession(model))
{
    try
    {
        using var unexpected = PpOcrV4Fp32Runtime.CreateProbabilitySession(model, cancelled);
        throw new InvalidDataException("Cancelled probability lease succeeded.");
    }
    catch (OperationCanceledException) { }
    using var network = PpOcrV4Fp32Runtime.CreateProbabilitySession(model);
    try
    {
        using var unexpected = PpOcrV4Fp32Runtime.CreateProbabilitySession(model);
        throw new InvalidDataException("Probability session exceeded the shared session budget.");
    }
    catch (EngineException error) when (error.Code == EngineError.BudgetExceeded) { }
    model.Dispose(); // Open leases must retain both mapped and packed weights.
    try
    {
        network.Run(input, output, cancelled);
        throw new InvalidDataException("Cancelled probability inference succeeded.");
    }
    catch (OperationCanceledException) { }
    Reject(() => network.Run(input.AsMemory(1), output));
    Reject(() => network.Run(input, output.AsMemory(1)));
    Reject(() => network.Run(output.AsMemory(1, input.Length), output));
    input[^1] = float.NaN;
    Reject(() => network.Run(input, output));
    input[^1] = 0;
    foreach (var asset in manifest.RootElement.GetProperty("raw_assets").EnumerateArray())
    {
        string id = asset.GetProperty("path").GetString()!;
        if (!id.StartsWith("pixels/line-", StringComparison.Ordinal)) continue;
        var format = asset.GetProperty("pixel_format").GetString() switch
        {
            "Gray8" => ImagePixelFormat.Gray8, "RGB24" => ImagePixelFormat.Rgb24,
            _ => throw new InvalidDataException(id)
        };
        var image = new ImageView(File.ReadAllBytes(Path.Combine(fixtures, id)),
            asset.GetProperty("width").GetInt32(), asset.GetProperty("height").GetInt32(),
            asset.GetProperty("stride_bytes").GetInt32(), format);
        try
        {
            direct.Run(in image, cancelled);
            throw new InvalidDataException("Cancelled inference succeeded.");
        }
        catch (OperationCanceledException) { }
        var result = direct.Run(in image);
        if (id == "pixels/line-0.gray8" && result.Text != "猫咪智能助手")
            throw new InvalidDataException("Known line changed.");
        Equal(id, session.Run(in image), result);
        PaddleCtcPreprocessor.Prepare48x320(in image, pixels, input);
        network.Run(input, output);
        CheckProbabilities(output, result);
        if (checkedLines == 0)
        {
            var repeat = new float[output.Length + 1];
            network.Run(input, repeat.AsMemory(1));
            SameBits(output, repeat.AsSpan(1));
            var strict = new ModelLoader(new()
            {
                MaxControlledBytes = 128L << 20,
                CpuKernels = new() { AllowFp32Accumulation = false }
            }, adapters: new(PpOcrV4Fp32Runtime.Adapter));
            using (strict.CpuScheduler)
            using (var strictModel = strict.Load(path))
            using (var full = PpOcrV4Fp32Runtime.CreateProbabilitySession(strictModel))
            using (var top = PpOcrV4Fp32Runtime.Module.CreateRecognitionSession(strictModel))
            {
                full.Run(input, output);
                CheckProbabilities(output, top.Run(in image));
            }
            if (strict.Budget.ReservedBytes != 0) throw new InvalidDataException("Strict model leaked resources.");
        }
#if CHECK_LEGACY
        Equal(id, legacy.Run(in image), result);
#endif
        checkedLines++;
    }
    network.Dispose();
    try
    {
        network.Run(input, output);
        throw new InvalidDataException("Disposed probability session accepted work.");
    }
    catch (EngineException error) when (error.Code == EngineError.Disposed) { }
}
if (checkedLines != 12 || loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || scheduler.ActiveCompute != 0)
    throw new InvalidDataException("Incomplete fixture coverage or leaked resources.");
direct.Dispose();
try
{
    direct.Run(default);
    throw new InvalidDataException("Disposed reader accepted work.");
}
catch (EngineException error) when (error.Code == EngineError.Disposed) { }
Console.WriteLine($"PASS PP-OCRv4 FP32, {checkedLines} lines, FP32 FMA={loader.Kernels.UsesFp32Fma}");

static void Equal(string id, OcrRecResult expected, OcrRecResult actual)
{
    if (actual.Text != expected.Text || !actual.CharacterIds.SequenceEqual(expected.CharacterIds) ||
        BitConverter.SingleToInt32Bits(actual.MeanConfidence) != BitConverter.SingleToInt32Bits(expected.MeanConfidence) ||
        !actual.Probabilities.Select(BitConverter.SingleToInt32Bits).SequenceEqual(expected.Probabilities.Select(BitConverter.SingleToInt32Bits)))
        throw new InvalidDataException($"Recognition or probability bits changed for {id}.");
}

static void Reject(Action operation)
{
    try { operation(); }
    catch (ArgumentException) { return; }
    throw new InvalidDataException("Invalid tensor buffers were accepted.");
}

static void SameBits(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
{
    if (!MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)))
        throw new InvalidDataException("Full probability bits changed.");
}

static void CheckProbabilities(ReadOnlySpan<float> output, OcrRecResult expected)
{
    var ids = new List<int>();
    int previous = -1;
    for (int step = 0; step < 40; step++)
    {
        var row = output.Slice(step * 6625, 6625);
        int best = 0;
        double sum = 0;
        for (int i = 0; i < row.Length; i++)
        {
            if (!float.IsFinite(row[i]) || row[i] is < 0 or > 1) throw new InvalidDataException("Invalid probability.");
            if (row[i] > row[best]) best = i;
            sum += row[i];
        }
        if (Math.Abs(1 - sum) > 2e-6) throw new InvalidDataException("Probabilities did not sum to one.");
        if (best != 0 && best != previous) ids.Add(best);
        previous = best;
    }
    if (!ids.SequenceEqual(expected.CharacterIds))
        throw new InvalidDataException("Decoded tensor disagrees with the image reader.");
}
