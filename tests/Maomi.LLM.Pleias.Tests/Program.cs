using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Pleias;

using var pleiasAssembly = File.OpenRead(Path.Combine(AppContext.BaseDirectory,
    "Maomi.LLM.Runtime.Ocr.Pleias.dll"));
using var peReader = new PEReader(pleiasAssembly);
MetadataReader metadata = peReader.GetMetadataReader();
string[] pleiasReferences = metadata.AssemblyReferences
    .Select(reference => metadata.GetString(metadata.GetAssemblyReference(reference).Name))
    .ToArray();
if (pleiasReferences.Any(name => name is "Maomi.LLM.Image" or "Maomi.LLM.Runtime.Ocr.Helper" ||
        name.StartsWith("SkiaSharp", StringComparison.Ordinal)))
    throw new InvalidOperationException("Pleias model adapter leaked an optional image dependency.");

if (args.Length != 0)
{
    if (args.Length != 3) throw new ArgumentException("Pass manifest, Python module path and image path.");
    using var realReader = PleiasRuntime.Load(args[0], new()
    {
        PythonModulePath = args[1],
        Threads = 4,
        StartupTimeout = TimeSpan.FromMinutes(2),
        RequestTimeout = TimeSpan.FromMinutes(2),
    });
    OcrImage realImage = OcrImage.Load(args[2]);
    PleiasOcrResult realResult = realReader.Recognize(realImage.AsView());
    Console.WriteLine(realResult.Markdown);
    Console.WriteLine($"MODEL {realResult.Model}; RUNTIME {realReader.RuntimeVersion}; TIME {realResult.Latency.TotalMilliseconds:F0}ms");
    return;
}

string root = Path.Combine(Path.GetTempPath(), "maomi-pleias-test-" + Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(root);
try
{
    string bundle = Path.Combine(root, "onnx");
    Directory.CreateDirectory(bundle);
    File.WriteAllText(Path.Combine(bundle, "manifest.json"), """
        {"name":"Pleias-OCR-Test","precision":"fp32","models":{
          "det":"det.onnx","orient2_page":"det.onnx","orient2_line":"det.onnx",
          "rec_base":"det.onnx","route_v2_enc":"det.onnx","route_v2_page":"det.onnx",
          "math_enc":"det.onnx","math_dec":"det.onnx","rel2":"det.onnx","rel2_gemb":"gemb.npy"},
         "configs":{"vocabs":"config.json","math_config":"config.json","math_vocab":"config.json",
          "pregate":"config.json","accept":"config.json"}}
        """, new UTF8Encoding(false));
    File.WriteAllText(Path.Combine(bundle, "det.onnx"), "fixture");
    File.WriteAllText(Path.Combine(bundle, "gemb.npy"), "fixture");
    File.WriteAllText(Path.Combine(bundle, "config.json"), "{}");

    string module = Path.Combine(root, "module");
    Directory.CreateDirectory(Path.Combine(module, "pleias_ocr"));
    File.WriteAllText(Path.Combine(module, "pleias_ocr", "__init__.py"), """
class PleiasOCR:
    def __init__(self, bundle, threads=4, device="cpu", no_arena=False, **overrides):
        self.manifest = {"name": "fake-pleias"}
        # Simulate a child that reads the header but stops consuming the pipe.
        import numpy as np
        original_empty = np.empty
        def allocate(size, *args, **kwargs):
            if size == 1024 * 1023:
                import time
                time.sleep(15)
            return original_empty(size, *args, **kwargs)
        np.empty = allocate

    def predict_image(self, image, page_id="page", **options):
        h, w = image.shape[:2]
        if image.ndim != 2:
            raise ValueError("expected grayscale image")
        if w == 1024 and h == 1024:
            if image.tobytes() != bytes(range(256)) * 4096:
                raise ValueError("corrupt frame")
        if w == 3:
            raise ValueError("test request failure")
        if w == 4:
            import time
            time.sleep(15)
        if w == 5:
            import os
            os._exit(7)
        return {
            "model": "fake-pleias",
            "page": page_id,
            "sent_size": [w, h],
            "latency_s": 0.01,
            "parsed": True,
            "json": {"page": {"width": w, "height": h}, "elements": []},
            "markdown": f"fixture:{w}x{h}:{options['script']}"
        }
""", new UTF8Encoding(false));

    using var reader = PleiasRuntime.Load(Path.Combine(bundle, "manifest.json"), new()
    {
        PythonExecutable = FindPython(),
        PythonModulePath = module,
        StartupTimeout = TimeSpan.FromSeconds(20),
        RequestTimeout = TimeSpan.FromSeconds(20),
    });
    byte[] rgb = [255, 0, 0, 0, 255, 0];
    var image = new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb, 2, 1, 6,
        Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Rgb24);
    PleiasOcrResult result = reader.Recognize(in image, new() { Script = "cjk" });
    if (result.Markdown != "fixture:2x1:cjk" || result.Document.GetProperty("page").GetProperty("width").GetInt32() != 2)
        throw new InvalidOperationException("Pleias worker result did not round-trip.");
    if (reader.RuntimeName != "pleias-ocr" || reader.BundleName != "fake-pleias")
        throw new InvalidOperationException("Pleias worker metadata did not round-trip.");
    byte[] gray = [32, 64];
    var grayImage = new Maomi.LLM.Runtime.Models.Ocr.ImageView(gray, 2, 1, 2,
        Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Gray8);
    PleiasOcrResult grayResult = reader.Recognize(in grayImage, new() { Script = "latin" });
    if (grayResult.Markdown != "fixture:2x1:latin")
        throw new InvalidOperationException("Pleias worker did not normalize Gray8 input.");
    // Includes NUL, CR/LF, quotes and non-UTF8 bytes. Padding must never enter the next frame.
    byte[] padded = new byte[1024 * 1025];
    for (int row = 0; row < 1024; row++)
        for (int col = 0; col < 1024; col++) padded[row * 1025 + col] = (byte)col;
    var large = new Maomi.LLM.Runtime.Models.Ocr.ImageView(padded, 1024, 1024, 1025,
        Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Gray8);
    long before = GC.GetAllocatedBytesForCurrentThread();
    if (reader.Recognize(large).Markdown != "fixture:1024x1024:auto")
        throw new InvalidOperationException("Binary frame lost pixels.");
    if (GC.GetAllocatedBytesForCurrentThread() - before > 2L * 1024 * 1024)
        throw new InvalidOperationException("Frame transport allocated more than twice the packed payload.");
    try
    {
        reader.Recognize(new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb, 3, 1, 3,
            Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Gray8));
        throw new InvalidOperationException("Worker failure was ignored.");
    }
    catch (PleiasOcrException error) when (error.Message.Contains("test request failure")) { }
    if (reader.Recognize(grayImage).Markdown != "fixture:2x1:auto")
        throw new InvalidOperationException("Worker lost synchronization after a failed request.");
    PleiasReader OpenWorker() => PleiasRuntime.Load(bundle, new()
    {
        PythonExecutable = FindPython(), PythonModulePath = module,
        RequestTimeout = TimeSpan.FromSeconds(1)
    });
    using (var blocked = OpenWorker())
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            blocked.Recognize(new ImageView(padded, 1024, 1023, 1025, ImagePixelFormat.Gray8));
            throw new InvalidOperationException("A blocked pipe write completed.");
        }
        catch (OperationCanceledException) { }
        catch (TimeoutException) { }
        if (timer.Elapsed > TimeSpan.FromSeconds(10))
            throw new InvalidOperationException("The write outlived the request deadline.");
    }
    using (var hung = OpenWorker())
    {
        try
        {
            hung.Recognize(new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb, 4, 1, 4,
                Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Gray8));
            throw new InvalidOperationException("The request timeout was ignored.");
        }
        catch (OperationCanceledException) { }
        catch (TimeoutException) { }
    }
    using (var crashed = OpenWorker())
    {
        try
        {
            crashed.Recognize(new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb, 5, 1, 5,
                Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Gray8));
            throw new InvalidOperationException("The worker exit was ignored.");
        }
        catch (PleiasOcrException) { }
    }
    using var fresh = OpenWorker();
    if (fresh.Recognize(grayImage).Markdown != "fixture:2x1:auto")
        throw new InvalidOperationException("Reopening a worker failed.");
    Console.WriteLine("PASS Pleias runtime process protocol and structured result.");
}
finally
{
    if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
}

static string FindPython()
{
    foreach (string executable in new[] { "python", "python3" })
    {
        try
        {
            var process = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(executable, "--version")
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            });
            process?.WaitForExit();
            if (process is { ExitCode: 0 }) return executable;
        }
        catch (System.ComponentModel.Win32Exception) { }
    }
    throw new InvalidOperationException("Python is required for Pleias integration tests.");
}
