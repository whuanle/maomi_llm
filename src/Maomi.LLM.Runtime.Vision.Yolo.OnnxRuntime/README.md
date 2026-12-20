# Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime

Optional CPU-only JIT backend for `Maomi.LLM.Runtime.Vision.Yolo`, using `Microsoft.ML.OnnxRuntime` 1.23.2. The core YOLO package remains pure C#, has no ONNX Runtime dependency and stays Native AOT compatible. This package is intentionally **not AOT compatible** and does not provide CUDA, DirectML, TensorRT or another GPU execution provider.

```csharp
using Maomi.LLM.Runtime.Models.Vision.Yolo;

using var model = YoloOnnxRuntime.Load("models/yolov8n-onnx", new YoloOnnxRuntimeOptions
{
    IntraOpNumThreads = 4,
    InterOpNumThreads = 1,
    MaxSessions = 4,
});
using var session = model.CreateSession();

YoloBox[] boxes = session.Detect(in image);
```

The loader uses the same directory, metadata, labels, byte-count and SHA-256 validation as the managed backend. It accepts one static FP32 input with shape `[1,3,640,640]` and one supported static FP32 detection output, and shares the core model/session contracts, preprocessing, decoding, class-aware NMS and coordinate restoration. A shared `InferenceSession` is retained by the model; every `YoloSession` owns independent fixed buffers and native tensor values. Use a separate public session for each concurrent request.

The package uses `CPUExecutionProvider`, sequential execution and all graph optimization. Cancellation is observed at the edges of the synchronous native `Run`: cancellation does not interrupt a native call already in progress. The isolated net11 JIT PackageReference consumer verifies package closure, fixture detection, model-close with a live session, and final process resource release; Native AOT is not claimed for this package.

## Final CPU baseline

The same-machine Release report is [`artifacts/yolo-benchmark/onnxruntime-v1.json`](../../artifacts/yolo-benchmark/onnxruntime-v1.json), SHA-256 `41FC378B60C777E6B9BA81F9AB05F3C96D1858FBDB1E6889D44C07D2AC00F95D`. It used Windows `10.0.26300`, X64, Intel i5-13600KF, 20 logical processors and .NET `11.0.0`, with 4 ORT intra-op threads, 1 inter-op thread, 3 warmups, 20 measured calls, 10 operations per concurrency worker and worker counts 1/2. This sets `IntraOpNumThreads=4`; it does not apply process affinity or an OS-level 4-core cap. The package default is up to 4 intra-op threads (`Math.Min(4, Environment.ProcessorCount)`).

| Case | Raw ORT mean | Detect mean / p50 / p95 | Serial / 2-worker ops/s | Boxes / checks |
| --- | ---: | ---: | ---: | ---: |
| `bus.png` | `22.81381 ms` | `25.0491` / `24.8179` / `26.0414 ms` | `39.88` / `55.44` | 5 / 98 |
| `zidane.png` | `22.801895 ms` | `24.783795` / `24.7527` / `25.0806 ms` | `40.55` / `57.47` | 3 / 98 |

Every detection passed the frozen [`yolo-real-model-acceptance.json`](../../tests/Maomi.LLM.Yolo.Tests/fixtures/yolo-real-model-acceptance.json) tolerances, manifest SHA-256 `76c66686792c8cb1de1cf1ba82b2c90882fb33fe49b0eb6414b9b6b8f4ca9ed9`; the 98 checks are not merely repeat-to-repeat self-comparisons. The report stores sanitized basenames and allowlisted metadata. It is the only benchmark JSON narrowly unignored, with no weights, images or model files committed.

This result is a CPU baseline. PyTorch and Ultralytics “real-time” figures commonly use optimized GPU, TorchScript/TensorRT/CUDA, smaller input, batching or other hardware. The local PyTorch is `2.6.0+cpu` and the RTX 4060 Ti was not used, so do not infer CPU/GPU equivalence. The package still does not support dynamic shape, FP16/INT8, YOLOv10 end-to-end, segmentation, pose or OBB.
