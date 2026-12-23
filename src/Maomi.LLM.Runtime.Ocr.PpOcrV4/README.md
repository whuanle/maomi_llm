# Maomi.LLM.Runtime.Ocr.PpOcrV4

Use `using var ocr = PpOcrV4Runtime.Load(path);` for a single reusable recognition session. Install `Maomi.LLM.Runtime.Ocr.Helper` and import `Maomi.LLM.Runtime.Models.Ocr` to call `ocr.Recognize("line.png").Text`.

## Opt into FP32 accumulation

For a standalone FP32 line reader install `Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32` and call `PpOcrV4Fp32Runtime.Load(path)` from `Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32`. Existing applications can continue using this package, including its batch and task APIs. Both v4 adapters register the same architecture, so choose one per loader.

For the fixed v4 recognition graph, use `using var ocr = PpOcrV4Runtime.LoadFp32(path);` to select the FP32 accumulation policy. With an explicit loader, set `CpuKernels = new() { AllowFp32Accumulation = true }` on the options before loading weights. Supported AVX2/FMA machines can reuse packed HWC weights across sessions. The default `Load` keeps the original accumulation policy. Floating point scores may differ between policies. The optimized path checks all channel bits before coalescing adjacent identical pixels and restores their original positions after any fused pointwise activation. The fixed v4 squeeze gates share about 1.14 MiB of extra packed weights per model. Their accumulation stays in double precision. Tracing retains the individual graph outputs.

The model expects a line fitting 320 × 48. The [CPU study](../../benchmarks/OcrCpu/README.md) uses an explicit resize for wider inputs and reports errors by width. It leaves the public image policy unchanged.

## Parallel recognition of independent text lines

For already cropped lines, reuse a batch across calls. Set the loader's CPU budget explicitly. Its default is one. Each worker reserves one session and about 3.33 MiB of controlled memory for the pinned recognition model. All workers share one set of model weights.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

const int workers = 4;
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 128L << 20, MaxCpuConcurrency = workers, MaxSessions = workers
}, adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
using var model = loader.Load(path);
using var batch = model.CreatePpOcrV4RecBatch(workers);

// lines is an array of PpOcrV4ImageSnapshot created with CopyFrom.
OcrRecResult[] results = batch.Run(lines, cancellationToken);
for (int i = 0; i < results.Length; i++)
    Console.WriteLine(results[i].Text);
```

`Run` preserves input order. To avoid retaining a whole decoded batch, use `batch.Run(count, read, cancellationToken)` with a synchronous reader returning an `ImageView` for each index. Keep the underlying pixels valid through recognition. For concurrent delivery use `batch.ForEach(count, read, completed, cancellationToken)`. Treat both callbacks as concurrent and avoid blocking on work using the same CPU budget. A failure or cancellation joins all workers before the call returns. Completed callbacks may already have delivered partial results.

Only one batch may run on an instance at a time. The shared scheduler limits CPU work across instances. Worker count cannot exceed its concurrency limit. The existing single-line and task APIs retain their original behavior.

## Model and task API

Pure C# CPU PP-OCRv4 family module. V4 owns profile selection, schema versions, dictionary checks, detector constraints and recognition sessions. It references Core, the shared OCR contracts and `Maomi.LLM.Runtime.Ocr.PaddleCtc`. Validation checks each neural weight against the pinned plan before mapping.

The production task entry uses `Maomi.LLM.Runtime.Inference`. It creates a lightweight Core session and runs Paddle preprocessing, fixed graph execution and CTC with Core CPU admission and worker scratch. The synchronous and task APIs share the same Paddle implementation.

For the pinned recognition model, `CpuKernelOptions.AllowFp32Accumulation = true` enables the packed channels-last convolution region on AVX2/FMA. The loader charges the packed filters to the model. Strict accumulation, trace and checkpoint paths retain the original NCHW execution. The detector is unchanged.

```csharp
using Maomi.LLM.Runtime.Inference;
// loader explicitly registers PpOcrV4Runtime.Adapter; model is loaded by that loader.
await using var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2 });
await using var tasks = runtime.CreatePpOcrV4RecSession(model);
PpOcrV4ImageSnapshot input;
{
    var image = new ImageView(pixels, width, height, stride, ImagePixelFormat.Rgb24);
    input = PpOcrV4ImageSnapshot.CopyFrom(in image);
}
var task = tasks.Submit(input, new() { Timeout = TimeSpan.FromSeconds(30), RequestId = "ocr-1" });
var completion = await task.Completion;
if (completion.Status == InferenceTaskStatus.Completed)
    Console.WriteLine(completion.Output!.Text);
```

`CopyFrom` is an explicit synchronous caller-owned allocation: validation precedes copying only pixel rows into private immutable storage. Keep source bytes valid and unchanged until it returns; afterwards the source can be modified, disposed or pooled. Row padding and unrelated tails are excluded. Core charges snapshot payload and headers for every admitted task; snapshots retained by the caller before/after admission are caller-owned memory. Preprocessing bytes and all activations are in the declared Core scratch. Results own independent immutable text/ID/probability snapshots.

The existing `model.CreatePpOcrV4RecSession().Run(in image, token)` below retains its synchronous borrowing and low-allocation compatibility behavior. It uses the older Core ModelSession/lease/workspace path, without Inference task IDs or deadlines. It does not submit or wait on nested tasks. Core currently has no synchronous ref-struct invocation API that could move this borrow into the new task queue without an owned copy. See the migration record（本地资料） for the exact scope, resource responsibilities and validation.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20 },
    adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
using var model = loader.Load("rec-f32.gguf");
using IOcrRecognitionSession session = model.CreatePpOcrV4RecSession();
// session.Run(in image) accepts a validated borrowed Gray8/RGB24 ImageView.
```

Only the frozen `maomi.ppocrv4.rec.f32.v1` profile is publicly executable. Detector v2 graphs are tested with raw tensors. The original v1 detector files remain invalid. Core dispatches ordinary, grouped and depthwise convolution. The packed recognition head reserves 3,206,756 additional bytes per loaded model. Diagnostic tracing retains the full probability output.

The alpha package migration moves `OcrRuntime` / `OcrRecSession` out of shared contracts. Use `PpOcrV4Runtime` / `PpOcrV4RecSession` and `CreatePpOcrV4RecSession` in namespace `Maomi.LLM.Runtime.Models.Ocr.PpOcrV4`. Shared ImageView, ImagePixelFormat, OcrRecResult and IOcrRecognitionSession remain in `Maomi.LLM.Runtime.Models.Ocr`. No implicit compatibility registration is supplied.

OpenCV resize attribution/license files ship under `notices/` in the package and `THIRD-PARTY-NOTICES/` in build/publish outputs. Preserve them when distributing this implementation.

See [family design](../../docs/models/ocr-family-modules.md) and validation（本地资料）.
