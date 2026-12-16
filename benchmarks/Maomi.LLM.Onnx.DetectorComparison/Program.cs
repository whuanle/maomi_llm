using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Onnx;
using Sdcb.SimdPaddleOCR.OnnxSharp;
using S = Sdcb.SimdPaddleOCR;

string root = Environment.GetEnvironmentVariable("OCR_MODELS") ?? "models";
string engine = Environment.GetEnvironmentVariable("OCR_ENGINE") ?? "maomi";
int samples = int.Parse(Environment.GetEnvironmentVariable("OCR_SAMPLES") ?? "21");
if (engine is not ("maomi" or "simd") || samples < 1) throw new ArgumentException();
var image = OcrImage.Load(Path.Combine(root, "images", "agenda.png"));
int side = Math.Max(image.Width, image.Height);
var square = new byte[side * side * 3];
Array.Fill(square, (byte)255);
for (int y = 0; y < image.Height; y++)
    image.AsView().Pixels.Slice(y * image.Width * 3, image.Width * 3).CopyTo(square.AsSpan(y * side * 3));

const int width = 640, plane = width * width;
var chw = new float[plane * 3];
S.PPOCRPreprocess.Det(square, side, side, side * 3, width, width, chw, S.ImagePixelFormat.Rgb24);
var hwc = new float[chw.Length];
for (int i = 0; i < plane; i++)
for (int c = 0; c < 3; c++) hwc[3 * i + c] = chw[c * plane + i];

foreach (string size in new[] { "tiny", "small" })
{
    string path = Path.Combine(root, $"pp-ocrv6-{size}-det-onnx", "inference.onnx");
    foreach (int threads in new[] { 1, 4 })
    {
        var result = new float[plane];
        if (engine == "simd")
        {
            using var file = File.OpenRead(path);
            using var model = Model.Load(file);
            using var graph = new CompiledModel(model, threads, releaseInput: true);
            using var session = OcrSessionFactory.Create(graph, S.OcrBackend.Cpu);
            session.Reshape([1, 3, width, width]);
            var input = session.InputIsNhwc ? hwc : chw;
            Measure(size, threads, "graph", () => session.RunInternal(input).CopyTo(result));
        }
        else
        {
            var loader = new ModelLoader(new()
            {
                MaxControlledBytes = 512L << 20, MaxCpuConcurrency = threads,
                CpuKernels = new() { AllowFp32Accumulation = true }
            });
            using var scheduler = loader.CpuScheduler;
            using var model = loader.LoadOnnx(path, [1, 3, width, width]);
            using var session = model.CreateSession();
            Measure(size, threads, "graph", () => session.Run(chw, result));
        }
        if (!result.All(float.IsFinite) || result.Max() < .5f) throw new InvalidDataException();
        File.WriteAllBytes($"{engine}-{size}-{threads}.bin", MemoryMarshal.AsBytes(result.AsSpan()));
    }

    int boxes = 0;
    if (engine == "simd")
    {
        using var file = File.OpenRead(path);
        using var detector = new S.PaddleOcrDetector(file, new()
        {
            Backend = S.OcrBackend.Cpu, LimitSideLength = width, MinSideLength = width
        }, intraOpThreads: 4);
        Measure(size, 4, "detect", () =>
        {
            var r = detector.Detect(square, side, side, side * 3, S.ImagePixelFormat.Rgb24);
            if (r.ResizedWidth != width || r.ResizedHeight != width) throw new InvalidDataException();
            boxes = r.Boxes.Length;
        });
    }
    else
    {
        using var detector = PpOcrV6Runtime.LoadDetector(path, width);
        Measure(size, 4, "detect", () => boxes = detector.Detect(
            new ImageView(square, side, side, side * 3, ImagePixelFormat.Rgb24)).Count);
    }
    Console.Error.WriteLine($"{engine} {size} {boxes} boxes");
}

void Measure(string size, int threads, string stage, Action run)
{
    using var proc = Process.GetCurrentProcess();
    var ms = new double[samples];
    for (int i = 0; i < 8; i++) run();
    var cpu = proc.TotalProcessorTime;
    long start = Stopwatch.GetTimestamp();
    for (int i = 0; i < samples; i++)
    {
        long t = Stopwatch.GetTimestamp();
        run();
        ms[i] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
    }
    double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    double cores = (proc.TotalProcessorTime - cpu).TotalMilliseconds / elapsed;
    double p50 = ms.Order().ElementAt(samples / 2);
    Console.WriteLine(JsonSerializer.Serialize(new { engine, size, threads, stage, p50, cores, ms }));
}
