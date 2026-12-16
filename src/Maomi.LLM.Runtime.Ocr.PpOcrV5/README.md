# Maomi.LLM.Runtime.Ocr.PpOcrV5

Use [Maomi.LLM.Models](https://www.nuget.org/packages/Maomi.LLM.Models) to download the pinned [PaddlePaddle Safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors/tree/485a9a9781535ad477de3b1eea5f96a2e7300d8d) and its matching `config.json`. Keep both files in the same directory. The recognition package includes the CTC alphabet and graph structure. All weights come from the downloaded file.

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

using var downloader = new ModelDownloader();
var model = await downloader.DownloadAsync("pp-ocrv5-mobile-rec-safetensors");
using var session = PpOcrV5Runtime.Load(model.EntryPath);
```

Use `using var ocr = PpOcrV5Runtime.Load(path);` for a single reusable recognition session. Install `Maomi.LLM.Runtime.Ocr.StbImageSharp` and import `Maomi.LLM.Runtime.Models.Ocr` to call `ocr.Recognize("line.png").Text`.

The original Maomi GGUF profile remains available.

- `maomi.ppocrv5.mobile.rec.f32.v1`: 18385 CTC classes, 309 nodes; model SHA256 `48d77c63ba70617f9f51aa693de53df5a7067be2fdef712ba7131c6737a09a1c`.

Register `PpOcrV5Runtime.Adapter` explicitly in ModelAdapterRegistry, load the corresponding `model-f32.gguf`, create an InferenceRuntime with the same loader.Budget and call `runtime.CreatePpOcrV5RecSession(model)`. Copy a synchronous Gray8/RGB24 ImageView with `PpOcrV5Runtime.Module.CopyImage(in image)`, then Submit the owned snapshot and await Completion. No ImageView is carried across await. No KV or old OCR session is allocated. Results are immutable caller-owned OcrRecResult snapshots.

Original ONNX and Paddle source files are offline reference assets. The adapter checks the pinned Mobile recognition profile, source, plan, tensor map, dictionary and every weight payload.

`Maomi.LLM.Runtime.Ocr.PaddleCtc` executes the V5 graph with the model's CPU mode, including AVX2 pointwise convolution and a scalar fallback. Core manages task identity, admission, scratch, cancellation and cleanup. OpenCV resize notices ship transitively. Model weights are external.

## CPU acceleration

Set `CpuKernels = new() { AllowFp32Accumulation = true }` in the loader options before loading the model to opt into the packed NHWC backbone on AVX2/FMA. This uses more resident weight memory and can change confidence values. The default keeps the original accumulation precision. Measurements and configuration（本地资料）.
