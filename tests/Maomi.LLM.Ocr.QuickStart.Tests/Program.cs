using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

if (args.Length > 1 && args[0] == "load-into")
{
    foreach (var file in args.Skip(1)) BorrowedImageTests.Run(File.ReadAllBytes(file));
    Console.WriteLine($"PASS borrowed RGB decode ({args.Length - 1} files)");
    return;
}

if (args is ["v6-page", var root])
{
#if NET9_0_OR_GREATER
    ForegroundTests.Check();
#endif
    V6PageTests.Run(root);
    return;
}

if (args.Length != 4)
    throw new ArgumentException("Usage: v3|v4|v5|v6 model-path line.png expected-text");

Func<string, CancellationToken, IOcrRecognitionSession> load = args[0] switch
{
    "v3" => PpOcrV3Runtime.Load,
    "v4" => PpOcrV4Runtime.Load,
    "v5" => PpOcrV5Runtime.Load,
    "v6" => PpOcrV6Runtime.Load,
    _ => throw new ArgumentException("Unknown OCR version.")
};
var cancelled = new CancellationToken(canceled: true);
Expect<OperationCanceledException>(() => load(args[1], cancelled).Dispose());
Expect<EngineException>(() => load(args[2], default).Dispose());

var bytes = File.ReadAllBytes(args[2]);
BorrowedImageTests.Run(bytes);
var ocr = load(args[1], default);
OcrRecResult result;
using (ocr)
{
    Expect<FileNotFoundException>(() => ocr.Recognize(args[2] + ".missing"));
    Expect<InvalidDataException>(() => ocr.Recognize(new byte[64]));
    Expect<OperationCanceledException>(() => ocr.Recognize(bytes, cancelled));
    result = ocr.Recognize(args[2]);
    using var stream = new MemoryStream(bytes);
    if (ocr.Recognize(stream).Text != result.Text || !stream.CanRead)
        throw new InvalidDataException("Stream ownership or recognition changed.");
    var image = OcrImage.Load(bytes);
    Expect<ArgumentOutOfRangeException>(() => image.Crop(1, 0, image.Width, image.Height));
    Expect<ArgumentOutOfRangeException>(() => image.Rotate(45));
    var crop = image.Crop(1, 1, image.Width - 2, image.Height - 2);
    var restored = crop.Rotate(90).Rotate(-90).Rotate(180).Rotate(180);
    if (!restored.AsView().CopyPackedPixels().SequenceEqual(crop.AsView().CopyPackedPixels()) ||
        ocr.Recognize(image.Rotate(90).Rotate(-90)).Text != result.Text)
        throw new InvalidDataException("Image geometry changed.");
    var repeated = ocr.Recognize(bytes);
    if (result.Text != args[3] || repeated.Text != result.Text ||
        !result.Probabilities.SequenceEqual(repeated.Probabilities))
        throw new InvalidDataException($"Unexpected text or confidence: {result.Text} / {repeated.Text}");
}
ocr.Dispose();
try { ocr.Recognize(bytes); throw new Exception("Disposed session accepted an image."); }
catch (EngineException e) when (e.Code == EngineError.Disposed) { }

if (args[0] is "v5" or "v6")
{
    var module = args[0] == "v5" ? PpOcrV5Runtime.Module : PpOcrV6Runtime.Module;
    var wrong = args[0] == "v5" ? PpOcrV6Runtime.Module : PpOcrV5Runtime.Module;
    Expect<EngineException>(() => wrong.Load(args[1]).Dispose());
    var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20,
        CpuKernels = new() { AllowFp32Accumulation = true } },
        adapters: new(PpOcrV5Runtime.Adapter, PpOcrV6Runtime.Adapter));
    using var scheduler = loader.CpuScheduler;
    using var model = loader.Load(args[1]);
    await using var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 1 });
    await using var session = module.CreateSession(runtime, model);
    var input = module.CopyImage(OcrImage.Load(bytes).AsView());
    var queued = await session.Submit(input).Completion;
    if (queued.Status != InferenceTaskStatus.Completed || queued.Output?.Text != result.Text)
        throw new InvalidDataException($"Queued recognition mismatch: {queued.Status} / {queued.Output?.Text}");

    // Changing one payload byte must fail before a session can use any weights.
    string path = Directory.Exists(args[1]) ? Path.Combine(args[1], "model.safetensors") : args[1];
    var temp = Directory.CreateTempSubdirectory();
    try
    {
        string copy = Path.Combine(temp.FullName, Path.GetFileName(path));
        if (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            File.Copy(Path.Combine(Path.GetDirectoryName(path)!, "config.json"), Path.Combine(temp.FullName, "config.json"));
        File.Copy(path, copy);
        using (var stream = File.Open(copy, FileMode.Open, FileAccess.ReadWrite))
        {
            stream.Position = stream.Length - 1;
            int last = stream.ReadByte();
            stream.Position--;
            stream.WriteByte((byte)(last ^ 1));
        }
        Expect<EngineException>(() => module.Load(copy).Dispose());
    }
    finally { temp.Delete(recursive: true); }
}

Console.WriteLine($"PASS {args[0]} {result.Text} ({result.MeanConfidence:F4})");

static void Expect<T>(Action action) where T : Exception
{
    try { action(); }
    catch (T) { return; }
    throw new Exception($"Expected {typeof(T).Name}.");
}
