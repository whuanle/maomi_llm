using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Ocr = Maomi.LLM.Runtime.Models.Ocr;

if (args is ["prepare-ocr-control", var controlPath])
{
    Fixtures.CreateFullWidthControl(controlPath);
    return;
}
if (args is ["prepare", var coco, var rows, var output, var font])
{
    Fixtures.Create(coco, rows, output, font);
    return;
}
if (args is ["ocr-batch" or "ocr-start" or "ocr-steady", var modelPath, var directory, var workers, var reportPath])
{
    int repeats = args[0] switch { "ocr-batch" => 0, "ocr-start" => 1, _ => 3 };
    OcrBatchBenchmark.Run(modelPath, directory, workers, reportPath, repeats);
    return;
}
if (args.Length != 5 || args[0] is not ("ocr" or "yolo") || args[3] is not ("full" or "scaled"))
    throw new ArgumentException("Expected <ocr|yolo> <model> <images> <full|scaled> <output.json>");
bool scale = args[3] == "scaled";
var inputs = Directory.GetFiles(args[2], "*.jpg").Order(StringComparer.Ordinal)
    .Select(path => (Id: Path.GetFileNameWithoutExtension(path), Data: File.ReadAllBytes(path))).ToArray();
if (inputs.Length == 0)
    throw new InvalidDataException("Missing JPEG inputs.");
if (args[0] == "yolo")
{
    using var model = YoloOnnxRuntime.Load(args[1], new() { IntraOpNumThreads = 4, InterOpNumThreads = 1 });
    using var session = model.CreateSession();
    float[] tensor = new float[3 * 640 * 640];
    Measure(bytes =>
    {
        long start = Stopwatch.GetTimestamp();
        var result = TurboJpegImageDecoder.DecodeToNchw(bytes, tensor, 640, 640, scale);
        double prepMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        var boxes = session.DetectNchw(tensor, result.Layout.SourceWidth, result.Layout.SourceHeight);
        return new Prediction(result.IsScaled, prepMs, null, boxes);
    });
}
else
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20 },
        adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
    using var model = loader.Load(args[1]);
    using var session = model.CreatePpOcrV4RecSession();
    Measure(bytes =>
    {
        long start = Stopwatch.GetTimestamp();
        var rgb = TurboJpegImageDecoder.DecodeForResize(bytes, 320, 48, out bool scaled, scale);
        double prepMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        var input = new Ocr.ImageView(rgb.Pixels.Span, rgb.Width, rgb.Height,
            rgb.StrideBytes, Ocr.ImagePixelFormat.Rgb24);
        var result = session.Run(in input);
        return new Prediction(scaled, prepMs, result.Text, null);
    });
}

void Measure(Func<byte[], Prediction> run)
{
    for (int i = 0; i < 4; i++)
        run(inputs[i % inputs.Length].Data);
    var predictions = new Prediction[inputs.Length];
    var latency = new double[inputs.Length];
    long allocated = GC.GetTotalAllocatedBytes(true);
    long start = Stopwatch.GetTimestamp();
    for (int i = 0; i < inputs.Length; i++)
    {
        long tick = Stopwatch.GetTimestamp();
        predictions[i] = run(inputs[i].Data);
        latency[i] = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
    }
    double elapsed = Stopwatch.GetElapsedTime(start).TotalSeconds;
    allocated = GC.GetTotalAllocatedBytes(true) - allocated;
    using var process = Process.GetCurrentProcess();
    var report = new
    {
        Model = args[0], Mode = args[3], Runtime = Environment.Version.ToString(),
        CpuCount = Environment.ProcessorCount, Count = inputs.Length,
        Scaled = predictions.Count(v => v.IsScaled), ImagesPerSecond = inputs.Length / elapsed,
        AllocatedBytesPerImage = allocated / (double)inputs.Length,
        PeakWorkingSet = process.PeakWorkingSet64,
        Results = inputs.Select((image, i) => new { image.Id, Ms = latency[i], Prediction = predictions[i] }),
    };
    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(args[4]))!);
    File.WriteAllText(args[4], JsonSerializer.Serialize(report));
    Console.WriteLine($"{args[0]} {args[3]} {inputs.Length} images, {report.ImagesPerSecond:F2}/s, scaled {report.Scaled}");
}

internal sealed record Prediction(bool IsScaled, double InputMs, string? Text, YoloBox[]? Boxes);
