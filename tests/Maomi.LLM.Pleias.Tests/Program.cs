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

    def predict_image(self, image, page_id="page", **options):
        h, w = image.shape[:2]
        if image.ndim != 2:
            raise ValueError("expected grayscale image")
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
