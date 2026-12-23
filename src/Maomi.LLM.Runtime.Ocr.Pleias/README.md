# Maomi.LLM.Runtime.Ocr.Pleias

Optional CPU document OCR adapter for Pleias-OCR and Pleias-OCR-Extended. The adapter starts the official `pleias-ocr` Python package in a persistent child process and keeps ONNX Runtime, NumPy and OpenCV outside the managed package. It does not install or load PyTorch.

```bash
python -m pip install git+https://github.com/PleIAs/pleias-ocr@cce6d306bfa456e2412070d8046556eaa46033dd
```

```csharp
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Pleias;

using var reader = PleiasRuntime.Load("models/pleias-ocr-extended/onnx/manifest.json",
    new PleiasRuntimeOptions { Threads = 4 });
OcrImage image = OcrImage.Load("contract.png"); // requires Maomi.LLM.Runtime.Ocr.Helper
PleiasOcrResult result = reader.Recognize(image.AsView());

Console.WriteLine(result.Markdown);
Console.WriteLine(result.Document);
```

`OcrImage` comes from the separate `Maomi.LLM.Runtime.Ocr.Helper` package; `PleiasReader` itself accepts the decoded `ImageView` contract and does not reference the image decoder.

`Maomi.LLM.Runtime.Ocr.Pleias` accepts only the raw `ImageView` contract. Install the optional
`Maomi.LLM.Runtime.Ocr.Helper` package to decode a file, byte array or stream first; this keeps the
model adapter free from image-decoder and native-asset dependencies.

The model catalog entries `pleias-ocr` and `pleias-ocr-extended` pin the MIT-licensed FP32 ONNX bundles. The default download excludes the optional 1.5 GiB Engram language model directory; Pleias automatically falls back to greedy handwriting decoding when that directory is absent. Set `UseHandwritingEngram = true` only after adding the optional files to the same `onnx/engram_v2_31lang` directory.

For document routing, `Script` accepts `auto`, `latin`/`base`, `cjk`, `rtl` and `world`. `Handwriting` and `SingleLine` accept `null` for automatic selection or `true`/`false` to override routing. The result contains Markdown plus the caller-owned JSON `Document`, including layout elements and page audit fields. Headers, footers and page numbers remain in structured JSON and are omitted from Markdown unless `IncludeFurniture` is enabled.

This adapter is the document-OCR facade from `PleiasOCR`. The separate upstream sheet-music and ancient-script readers are not exposed by this package. Python 3.10 or newer and a matching `pleias-ocr` installation are required; `PythonExecutable` and `PythonModulePath` support virtual environments and packaged Python deployments. Cancellation can stop a request before it is sent and terminates a worker that is already blocked, because cancellation cannot interrupt a native ONNX Runtime call inside the child process.
