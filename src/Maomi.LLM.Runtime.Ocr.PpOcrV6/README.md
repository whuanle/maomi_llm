# Maomi.LLM.Runtime.Ocr.PpOcrV6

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

## Model export and advanced usage

This module runs the pinned FP32 PP-OCRv6 Tiny recognition model on CPU. It accepts Gray8 or RGB24 text lines with a fixed network input of 1 × 3 × 48 × 320 and 6,906 CTC classes. The package contains no weights. Detection, page layout, Small and Medium variants are outside this profile.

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
