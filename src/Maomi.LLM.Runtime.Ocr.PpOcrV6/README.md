# Maomi.LLM.Runtime.Ocr.PpOcrV6

Use [Maomi.LLM.Models](https://www.nuget.org/packages/Maomi.LLM.Models) to download the pinned [PaddlePaddle Safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors/tree/6f2d2d51b4b4226d7a2329a02f416f4994106f3a) and its matching `config.json`. Keep both files in the same directory. The recognition package includes the CTC alphabet and graph structure. All weights come from the downloaded file.

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

using var downloader = new ModelDownloader();
var model = await downloader.DownloadAsync("pp-ocrv6-tiny-rec-safetensors");
using var session = PpOcrV6Runtime.Load(model.EntryPath);
```

The same call accepts [cstr GGUF](https://huggingface.co/cstr/PP-OCRv6_tiny_rec-GGUF/tree/048985e2a4d59ba3cb3387c7b6580a6e8d11886d) with ID `pp-ocrv6-tiny-rec-gguf-f16` or `pp-ocrv6-tiny-rec-gguf-f32`. The F16 file uses FP32 arithmetic after loading. The optional offline export below reproduces the older Maomi GGUF from ONNX.

## Read upright pages

Install [Maomi.LLM.Runtime.Ocr.StbImageSharp](https://www.nuget.org/packages/Maomi.LLM.Runtime.Ocr.StbImageSharp) to decode the image. Use a Tiny or Small ONNX detector and a Small or Medium recognizer.

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

using var downloader = new ModelDownloader();
var det = await downloader.DownloadAsync("pp-ocrv6-tiny-det-onnx", "models");
var rec = await downloader.DownloadAsync("pp-ocrv6-small-rec-safetensors", "models");

using var detector = PpOcrV6Runtime.LoadDetector(det.EntryPath);
using var recognizer = PpOcrV6Runtime.Load(rec.EntryPath);
var page = OcrImage.Load("agenda.png");

foreach (var (box, result) in detector.Recognize(page.AsView(), recognizer))
{
    Console.WriteLine($"({box.X}, {box.Y})  {result.Text}");
}
```

Use `pp-ocrv6-small-det-onnx` for the larger detector. For recognition choose `pp-ocrv6-small-rec-` or `pp-ocrv6-medium-rec-` with the suffix `onnx`, `safetensors`, `gguf-f16` or `gguf-f32`. All use `PpOcrV6Runtime.Load` and an embedded 18,710-class alphabet. Safetensors requires the matching config.json. The CPU loader widens half weights, folds batch normalization where needed, and flushes subnormal parameters to zero in the bound graph. No model conversion or external inference engine is required.

Detection uses a 640-pixel square canvas by default, connected foreground components and horizontal boxes in original pixel coordinates. On AVX2/FMA CPUs the detector can use up to four threads per instance. The detector does not rectify tilted text or reconstruct table layout. Long lines are resized to fit 320 × 48. For known positions, crop the page directly and skip detection. The queued `Module` and `Adapter` APIs below cover Tiny recognition only.

## Recognize an image

Add `Maomi.LLM.Runtime.Ocr.StbImageSharp` to read a cropped text line from a file or encoded bytes.

```csharp
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

using var ocr = PpOcrV6Runtime.Load("models/ppocrv6-tiny.gguf");
var result = ocr.Recognize("line-0.png");
Console.WriteLine(result.Text);
```

Reuse the session for sequential images. With decoded pixels you can call `ocr.Run(in view)` without the image extension. Disposing `ocr` releases its session, model and CPU scheduler.

## Optional Maomi GGUF export and advanced usage

This module runs the pinned FP32 PP-OCRv6 Tiny recognition model on CPU. It accepts Gray8 or RGB24 text lines with a fixed network input of 1 × 3 × 48 × 320 and 6,906 CTC classes. The package contains no weights. This legacy profile is separate from the Small and Medium sessions above.

Use the [offline exporter](../../tools/model-export/export_ppocrv6_tiny.py) with the [SimdPaddleOCR model directory](https://github.com/sdcb/SimdPaddleOCR/tree/6c879aad45de8fcf870a65c9531d3bc7da72fb77/models). Export once per model. The source hash, dictionary and final GGUF digest are checked. The profile name `maomi.ppocrv6.tiny.rec.bench.f32.v1` preserves compatibility with the original comparison export.

```powershell
python tools/model-export/export_ppocrv6_tiny.py --source ../SimdPaddleOCR/models --output artifacts/ppocr6-tiny
```

The [comparison guide](../../benchmarks/Maomi.LLM.Ocr.CpuComparison/README.md) records the Python versions and optional validation fixtures. Production inference uses C# only.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20 },
    adapters: new ModelAdapterRegistry(PpOcrV6Runtime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load("artifacts/ppocr6-tiny/model-f32.gguf");
await using var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 1 });
await using var session = runtime.CreatePpOcrV6RecSession(model);
var image = new ImageView(rgbBytes, width, height, width * 3, ImagePixelFormat.Rgb24);
var input = PaddleCtcImageSnapshot.CopyFrom(in image);
var result = await session.Submit(input).Completion;
if (result.Status == InferenceTaskStatus.Completed)
    Console.WriteLine(result.Output!.Text);
```

The caller supplies the packed RGB bytes and dimensions. Use distinct sessions for simultaneous requests. The observer API selects the full probability path for validation.


## CPU acceleration

Set `CpuKernels = new() { AllowFp32Accumulation = true }` in the loader options before loading the model to opt into the packed NHWC backbone on AVX2/FMA. This uses more resident weight memory and can change confidence values. The default keeps the original accumulation precision. Measurements and configuration（本地资料）.

## Concurrent Tiny detection

`PpOcrV6Runtime.LoadDetector(path)` automatically uses the dedicated 640 × 640 Tiny FP32 plan on compatible AVX2/FMA systems. The Small detector and other input sizes keep their existing execution plans. For the full probability map on preprocessed inputs, reference `Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32` directly.

Use `PpOcrV6Runtime.LoadTinyDetectorSessions(loader, path, count)` to share one model. Configure the loader with FP32 accumulation enabled and at least `count` sessions and CPU permits. Each detector owns its input, output, and workspace. Use `DetectSingleThread` for one page per worker, or `Detect` when a single page has the CPU budget. Dispose every detector, then the caller-owned scheduler.
