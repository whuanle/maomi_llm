# YOLO Detection Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add local Ultralytics YOLO detection support for exported ONNX models, retaining a complete pure C#/Native AOT CPU path and adding an optional isolated ONNX Runtime CPU JIT backend without model downloads or runtime Python dependencies.

**Architecture:** Reuse `ModelLoader`, `CpuScheduler`, `Runtime.Onnx`, `YoloSession`, raw RGB image contracts, and existing bounded lifecycle conventions. Convert `.pt` only in the existing Python model-export tool; keep `.onnx`, labels and metadata in a standalone package directory and execute preprocessing/postprocessing in C#. The core remains pure C#/AOT compatible; the separate `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` package replaces only graph execution with `Microsoft.ML.OnnxRuntime` 1.23.2 `CPUExecutionProvider` and explicitly remains non-AOT.

**Tech Stack:** C# / .NET 8–11, existing pure-C# ONNX compiler, optional Microsoft.ML.OnnxRuntime 1.23.2 CPU package, StbImageSharp, Python Ultralytics exporter, ONNX checker, unittest.

**Completion:** Tasks 1–11 are implemented and accepted within the documented scope. Windows x64 JIT, core multi-target packaging, package-consumer win-x64 Native AOT, Web win-x64 Native AOT, complete Web integration, real-model tensor parity, the managed fast-path baseline, the isolated optional ORT package consumer and final same-machine ORT 1.23.2 benchmark are complete. The optional backend is CPU-only JIT, not AOT, and no CUDA/DirectML/TensorRT support is added. YOLO11n trained-model quality remains unverified because no trained weights were available.

---

## Completed prerequisite

- [x] Added `tools/model-export/export_yolo_onnx.py`.
- [x] Added unit coverage in `tools/model-export/test_yolo_onnx_export.py`.
- [x] Updated `tools/model-export/README.md`.
- [x] Verified the export tool with `python -m unittest discover -s tools/model-export -p 'test_yolo_onnx_export.py'`.

### Task 1: Add public package and frozen data contracts

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/Maomi.LLM.Runtime.Vision.Yolo.csproj`
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloContracts.cs`
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloRuntime.cs`
- Create: `tests/Maomi.LLM.Yolo.Tests/Maomi.LLM.Yolo.Tests.csproj`
- Create: `tests/Maomi.LLM.Yolo.Tests/Program.cs`
- Modify: `Maomi.LLM.slnx`

- [x] **Step 1: Write failing public-contract test**

```csharp
static void Check(bool ok) { if (!ok) throw new InvalidOperationException("Test assertion failed."); }

var options = new YoloOptions { ConfidenceThreshold = 0.25f, IouThreshold = 0.45f, MaxDetections = 300 };
Check(options.ConfidenceThreshold == 0.25f);
Check(options.IouThreshold == 0.45f);
Check(options.MaxDetections == 300);

byte[] pixels = new byte[3];
var image = new YoloImage(pixels, 1, 1, 3);
Check(image.Width == 1 && image.Height == 1 && image.StrideBytes == 3);
Console.WriteLine("PASS YOLO contracts.");
```

Expected: build fails because `YoloOptions` and `YoloImage` do not exist.

- [x] **Step 2: Run test and verify it fails**

Run:

```powershell
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release
```

Expected: compile error naming `YoloOptions` or `YoloImage`.

- [x] **Step 3: Add contracts and package project**

```csharp
public enum YoloPixelFormat { Rgb24 = 3 }

public readonly record struct YoloBox(
    float X,
    float Y,
    float Width,
    float Height,
    int ClassId,
    string ClassName,
    float Confidence);

public sealed record YoloOptions
{
    public float ConfidenceThreshold { get; init; } = 0.25f;
    public float IouThreshold { get; init; } = 0.45f;
    public int MaxDetections { get; init; } = 300;
}

public readonly ref struct YoloImage
{
    public YoloImage(ReadOnlySpan<byte> pixels, int width, int height, int stride)
    {
        if (width is <= 0 or > 4096 || height is <= 0 or > 4096)
            throw new ArgumentOutOfRangeException(nameof(width));
        if (stride < width * 3)
            throw new ArgumentOutOfRangeException(nameof(stride));

        long rowBytes = (long)width * 3;
        long extent = ((long)height - 1) * stride + rowBytes;
        if (extent > 16 * 1024 * 1024)
            throw new EngineException(EngineError.InputLimitExceeded, "YOLO image is too large.", "image");
        if (pixels.Length < extent)
            throw new ArgumentException("Pixel buffer is shorter than the image extent.", nameof(pixels));

        Pixels = pixels;
        Width = width;
        Height = height;
        StrideBytes = stride;
    }

    public ReadOnlySpan<byte> Pixels { get; }
    public int Width { get; }
    public int Height { get; }
    public int StrideBytes { get; }
}
```

The project should target `net11.0;net10.0;net9.0;net8.0`, reference `Maomi.LLM.Runtime.Onnx`, set `IsAotCompatible=true`, and be added to `Maomi.LLM.slnx`.

- [x] **Step 4: Run and pass contract test**

Run:

```powershell
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release
```

Expected: `PASS YOLO contracts.`

### Task 2: Implement metadata and model-directory loading

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloMeta.cs`
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloRuntime.cs`
- Modify: `tests/Maomi.LLM.Yolo.Tests/Program.cs`

- [x] **Step 1: Add failing metadata tests**

```csharp
Expect<ArgumentException>(() => YoloRuntime.Load(directoryWithMissingMeta));
Expect<InvalidDataException>(() => YoloRuntime.Load(directoryWithWrongTask));
Expect<NotSupportedException>(() => YoloRuntime.Load(directoryWithDynamicExport));
Console.WriteLine("PASS YOLO metadata.");
```

Use C# exception types `ArgumentException`, `InvalidDataException`, and `NotSupportedException` explicitly.

- [x] **Step 2: Run test and verify it fails**

Expected: missing `YoloRuntime.Load` or missing metadata fixture behavior.

- [x] **Step 3: Implement strict metadata loading**

Load and validate:

- `meta.json` exists and `schema == maomi-yolo-onnx-export-v1`
- `task == detect`
- `names` is a nonempty array of unique, nonempty strings
- `labels.txt` exists and line count equals `names.Count`
- ONNX file exists and SHA-256 matches `onnx.sha256`
- export format is `onnx`
- `nms == false`
- `half == false`
- `dynamic == false`
- export image size is `[640,640]`
- source SHA-256 is not required to match a local file because `.pt` is intentionally absent at runtime

Do not read or require the `.pt` file at Runtime load time.

- [x] **Step 4: Run metadata test**

Expected: `PASS YOLO metadata.`

### Task 3: Implement bounded letterbox preprocessing

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloPreprocessor.cs`
- Modify: `tests/Maomi.LLM.Yolo.Tests/Program.cs`

- [x] **Step 1: Write letterbox golden test**

Golden fixture requirements:

- Input 100×50 RGB24, one red pixel at `(0,0)`
- Model input 640×640
- Scale 6.4
- No width padding; 160 pixels top/bottom padding
- Red pixel maps to output channel R at NCHW input index `(0 * 640 * 640)` plus padding offset
- Reverse mapping maps `(x=0,y=160)` to `(0,0)`

- [x] **Step 2: Run test and verify it fails**

Expected: missing `YoloPreprocessor` or wrong padding.

- [x] **Step 3: Implement NCHW preprocess and return mapping metadata**

```csharp
internal readonly record struct YoloLetterbox(int ModelWidth, int ModelHeight,
    float Scale, int PadLeft, int PadTop, int SourceWidth, int SourceHeight);

internal sealed class YoloPreprocessor
{
    public YoloLetterbox Prepare(in YoloImage image, int modelSize, float[] input,
        CancellationToken cancellationToken);

    public YoloBox Restore(YoloBox box, in YoloLetterbox letterbox);
}
```

Use Ultralytics padding `114/255`, ties-to-even resized extents, uint8 bilinear interpolation and the theoretical gain for reverse mapping. Clip restored XYXY coordinates to the original image.

- [x] **Step 4: Run preprocess test**

Expected: exact width scale and padding golden values pass.

### Task 4: Implement raw tensor decoding and NMS

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloOutput.cs`
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloPostProcessor.cs`
- Modify: `tests/Maomi.LLM.Yolo.Tests/Program.cs`

- [x] **Step 1: Write synthetic layout and NMS tests**

Test cases:

- `[1,84,2]` with two boxes, one person and one car
- `[1,2,84]` transposed layout
- `[1,85,2]` YOLOv5 objectness layout
- NaN coordinate and Infinity confidence rejected
- Confidence below threshold removed
- Same-class IoU over threshold removed
- Different-class IoU over threshold retained
- `MaxDetections=1` keeps the highest confidence result

- [x] **Step 2: Run tests and verify they fail**

Expected: missing `YoloPostProcessor` and `YoloOutputLayout`.

- [x] **Step 3: Implement layout detection and NMS**

Supported first release layouts:

```text
[1,84,N]  / [1,N,84]
[1,85,N]  / [1,N,85]
```

Reject `[1,K,6]` end-to-end YOLOv10 output in Task 4 and return `NotSupportedException` with the exact shape. Proposal-major `[1,N,6]` is conservatively rejected because it can be indistinguishable from a two-class raw output.

Implement class-aware NMS using `IouThreshold`, but do not mutate the original ONNX output buffer.

- [x] **Step 4: Run postprocess tests**

Expected: layout, coordinate, confidence and NMS golden cases pass.

### Task 5: Add the YOLO graph to the existing ONNX compiler

**Files:**
- Modify: `src/Maomi.LLM.Runtime.Onnx/Lowering.cs`
- Modify: `src/Maomi.LLM.Runtime.Onnx/Proto.cs` if a missing protobuf field is required
- Modify: `src/Maomi.LLM.Runtime.Onnx/README.md`
- Create: `tests/Maomi.LLM.Yolo.Tests/fixtures/README.md`
- Modify: `tests/Maomi.LLM.Yolo.Tests/Program.cs`

- [x] **Step 1: Capture the available graph metadata**

Place a locally supplied YOLO ONNX fixture outside Git if it is too large, and record a SHA-256 and source license in `fixtures/README.md`.

Run a graph-probe command for the real model:

```powershell
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release -- --onnx-probe <yolo.onnx>
```

Expected: either an existing compiler load success or an exact unsupported operator/shape/error line.

Result: no trained model was available, so Task 5 used a locally synthesized, untrained 640×640 YOLO11n opset-17 graph outside Git. It is 10,674,421 bytes with SHA-256 `deb73f3db81e260fa4ed825cc0bb3f1b53673825fdc58dd9be8107c20d91be88`; the source architecture came from the installed Ultralytics `yolo11n.yaml`.

- [x] **Step 2: Add graph compatibility probes and numeric fixtures**

Test an official or local YOLO ONNX using:

```csharp
using var model = loader.LoadOnnx(yoloOnnxPath, [1, 3, 640, 640]);
using var session = model.CreateSession();
Check(model.Input.Shape.SequenceEqual(new[] { 1, 3, 640, 640 }));
Check(model.Output.Elements > 0);
Console.WriteLine("PASS YOLO ONNX graph.");
```

Result: `YoloOnnxGraphTests` covers deterministic two/three-way `Split`, non-last-axis `Softmax`, static Shape/Gather integer arithmetic and omitted-ROI `Resize`. The synthetic full graph probe accepts `[1,3,640,640]` and produces finite FP32 `[1,84,8400]` output.

- [x] **Step 3: Extend only missing operators**

The implementation may modify `Lowering.cs` for operators proven missing by the real graph, then add isolated numeric tests. Do not add a generic unknown-operator fallback.

Re-run:

```powershell
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release -- --onnx-probe <yolo.onnx> --bench
```

Expected: model loads and output tensor is a finite FP32 tensor.

Implemented subset: bounded `Split`, opset-13 arbitrary-axis `Softmax`, static INT64 Gather vectors and `Add/Sub/Mul/Div`, omitted Resize ROI, and validation of Resize `cubic_coeff_a=-0.75`. The full probe compiles 408 nodes with a 29,520,512-byte workspace and passes numeric finiteness checks.

- [x] **Step 4: Document the exact supported graph subset**

Update `src/Maomi.LLM.Runtime.Onnx/README.md` with only the operators and shape constraints verified from the real fixture.

### Task 6: Bind session, cancellation and lifecycle

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloModel.cs`
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloSession.cs`
- Modify: `src/Maomi.LLM.Runtime.Vision.Yolo/YoloRuntime.cs`
- Modify: `tests/Maomi.LLM.Yolo.Tests/Program.cs`

- [x] **Step 1: Add lifecycle tests**

```csharp
using var model = YoloRuntime.Load(directory);
using var a = model.CreateSession();
using var b = model.CreateSession();

Expect<InvalidOperationException>(() => a.Detect(image)); // while a is already running in a concurrency test
model.Dispose();
a.Detect(image); // existing session remains usable after model close
b.Dispose();
Expect<ObjectDisposedException>(() => b.Detect(image));
```

Use an actual blocking trace or cancellation hook for the Busy test rather than timing.

- [x] **Step 2: Run tests and verify expected failures**

Expected: session lifecycle behavior is not implemented.

- [x] **Step 3: Implement model/session wrappers**

- `YoloRuntime.Load` loads metadata and the ONNX graph once into a `YoloModel`
- `YoloModel.CreateSession` reserves one independent OnnxSession
- `YoloSession.Detect` returns `YoloBox[]`, validates options, reserves preprocessor scratch, runs OnnxSession, decodes and NMSes
- cancellation is checked before preprocess, during image conversion, after graph execution and before postprocess commits
- model close retains existing sessions and frees only after the final session release

- [x] **Step 4: Run lifecycle tests**

Implemented in `YoloModel.cs` and `YoloSession.cs`. The model compiles the verified ONNX stream with `[1,3,640,640]`, validates the supported output layout, reserves independent session buffers, and retains graph lifetime until the final session closes. `Maomi.LLM.Yolo.Tests` passes end-to-end coordinate restoration, Busy, cancellation, close, budget rollback and session-slot checks with the generated fixed-output fixture.

### Task 7: Add optional encoded-image extension package

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.StbImageSharp/Maomi.LLM.Runtime.Vision.StbImageSharp.csproj`
- Create: `src/Maomi.LLM.Runtime.Vision.StbImageSharp/YoloImageExtensions.cs`
- Create: `tests/Maomi.LLM.Yolo.Tests/YoloImageDecodeTests.cs`

- [x] **Step 1: Add decode tests**

Test PNG and JPEG from a known local fixture and verify width, height, RGB24 stride and no row padding loss.

- [x] **Step 2: Implement extension methods**

```csharp
public static IReadOnlyList<YoloBox> Detect(this YoloSession session,
    string imagePath, YoloOptions? options = null,
    CancellationToken cancellationToken = default);

public static IReadOnlyList<YoloBox> Detect(this YoloSession session,
    byte[] encodedImage, YoloOptions? options = null,
    CancellationToken cancellationToken = default);
```

These encoded-image overloads intentionally use `IReadOnlyList<YoloBox>` as the `StbImageSharp` extension abstraction. The underlying raw-RGB core method is `YoloSession.Detect(in YoloImage, ...)` and returns `YoloBox[]`.

- [x] **Step 3: Run decode tests**

Expected: PNG/JPEG decode produces identical RGB24 values for a known fixture.

### Task 8: Add local-only Web API support

**Files:**
- Modify: `src/Maomi.LLM.Web/Inference.cs`
- Modify: `src/Maomi.LLM.Web/Program.cs` if configuration registration is required
- Modify: `src/Maomi.LLM.Web/Maomi.LLM.Web.csproj`
- Create: `tests/Maomi.LLM.Yolo.Tests/YoloWebTests.cs` or a Web test project entry

- [x] **Step 1: Add failing route test**

Verify:

- `/v1/vision/detect` with no active local model returns 409
- unknown model returns 404
- malformed image returns 400
- confidence outside `[0,1]` returns 400
- valid request returns original-pixel boxes

- [x] **Step 2: Implement explicit local model registration**

The Web host reads `MAOMI_YOLO_MODEL_DIR` and only loads directories containing valid `meta.json` and SHA-256-matched ONNX files. Do not add catalog entries or downloader entries for YOLO.

- [x] **Step 3: Run Web tests**

Expected: status codes and response JSON match the scheme document.

### Task 9: Real-model and package acceptance

**Files:**
- Modify: `docs/models/support-matrix.md`
- Modify: `docs/models/yolo-detection-support.md`
- Modify: `src/Maomi.LLM.Runtime.Vision.Yolo/README.md`
- Modify: `src/Maomi.LLM.Runtime.Vision.StbImageSharp/README.md`

- [x] **Step 1: Run available official-model golden tests**

Use a locally supplied `.pt` or `.onnx` and a license-approved fixture. Record the source SHA-256 and fixture license, but do not place `.pt` or unauthorized weights in Git.

Run:

```powershell
python tools/model-export/export_yolo_onnx.py --input C:\models\yolo11n.pt --output-dir C:\models\yolo11n
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release -- <yolo11n-directory>
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release -- <yolo8n-directory>
```

Result: locally supplied YOLOv8n passed fixed ONNX load, finite boxes, repeat stability and Python/C# tensor parity on `bus.png` and `zidane.png`. No trained YOLO11n weights were available, so no YOLO11n quality claim is made.

- [x] **Step 2: Build package and consumer matrix**

Run:

```powershell
dotnet run --project tests/Maomi.LLM.Yolo.Tests -c Release
dotnet build src/Maomi.LLM.Runtime.Vision.Yolo/Maomi.LLM.Runtime.Vision.Yolo.csproj -c Release
dotnet build src/Maomi.LLM.Web/Maomi.LLM.Web.csproj -c Release
```

Result: the YOLO suite passes; both packages pack for net8/net9/net10/net11 with DLL/PDB/README payloads, and the pure PackageReference consumer runs real `bus.png` inference on every target framework. The package consumer and Web both pass win-x64 Native AOT publish; the Web Release build, OpenAPI/static assets, authentication, validation, per-model gate and cross-model shared-budget 429 integration paths also pass. Final hardening restricts export/runtime opsets to the compiler-supported 11–17 set and verifies metadata opset, graph opset, output layout and class names end to end.

- [x] **Step 3: Update support statements**

Update the support matrix and package README only after the real-model acceptance passes. Use exact supported versions, exports and platforms; do not claim Linux/macOS or Native AOT without verification.

- [x] **Step 4: Final design-plan review**

Verify every requirement in `docs/models/yolo-detection-support.md` has a corresponding task above:

- `.pt` export: completed prerequisite
- metadata: Task 2
- preprocess: Task 3
- decode/NMS: Task 4
- ONNX graph: Task 5
- lifecycle: Task 6
- image decode: Task 7
- Web API: Task 8
- real-model/package acceptance: Task 9
- optional ONNX Runtime CPU backend and isolated package/benchmark acceptance: Task 11

### Task 10: Real-model performance acceptance

**Files:**
- Modify: `docs/models/yolo-detection-support.md`
- Modify: `docs/models/support-matrix.md`
- Modify: `tests/Maomi.LLM.Yolo.Tests/fixtures/README.md`
- Modify: `docs/superpowers/plans/2026-12-19-yolo-detection-support.md`

- [x] **Step 1: Freeze exact real-model expectations**

Pin YOLOv8n source SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`, ONNX SHA-256 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`, input `[1,3,640,640]`, output `[1,84,8400]`, image hashes, detection options, tensor tolerances and expected boxes in `yolo-real-model-acceptance.json`. Keep the trained files, Python tensors and images out of Git.

- [x] **Step 2: Verify real-model repetition and tensor parity**

`bus.png` repeats exactly 5 times with 5 boxes and `zidane.png` repeats exactly 5 times with 3 boxes. The C# input tensor has 0 mismatches and maximum absolute difference 0 for both images. Output maximum absolute differences are `0.000579833984375` for bus and `0.0008544921875` for zidane, below the frozen output tolerance `0.001`.

- [x] **Step 3: Preserve the measured Release baseline**

Reproduce the historical `artifacts/yolo-benchmark/yolo-benchmark.json` from the strict acceptance package without downloading weights. The accepted run used Microsoft Windows 10.0.26300, X64, .NET 11.0.0, 20 logical processors, managed `MaxCpuConcurrency=2`, 3 warmups, 20 measured `Detect`/pipeline iterations and 10 measured iterations per concurrency worker. Its report SHA-256 is `cd83dcc97c1db4acd2baea0b1bffb3acebcd91fa1c30a7de1d7239311900f01f`. It is the managed strict FP32 baseline: `AllowFp32Accumulation=false` disabled the existing `UsesFp32Fma` FP32 FMA/AVX2 partitions, causing the approximately `600–670 ms/image` result. Preprocessing and NMS were not the cause.

- [x] **Step 4: Record exact latency, allocation and throughput results**

Bus has preprocess/ONNX/NMS means `1.84008` / `665.36648` / `0.84818` ms, `Detect` mean/p50/p95 `670.32483` / `669.6646` / `673.7927` ms, 184 B/op, serial `1.4966571638415593`, 1-worker `1.4942071679986728`, and 2-worker `2.9849121941811942` ops/s. Zidane has preprocess/ONNX/NMS means `1.434645` / `661.841035` / `0.71592` ms, `Detect` mean/p50/p95 `663.00613` / `662.25` / `667.4416` ms, 120 B/op, serial `1.5092368844032156`, 1-worker `1.5093023738790714`, and 2-worker `3.0096573282417154` ops/s. Each image has 98 exact repeated-detect checks.

Result: the frozen real-model manifest, parity evidence and benchmark table are complete. Results are descriptive for this Windows/.NET 11 machine and do not expand Linux/macOS or other-model claims; Windows x64 Web and PackageReference Native AOT are explicitly covered by the new verification evidence.

### Task 11: Add optional ONNX Runtime CPU backend and final acceptance

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime/`
- Modify: `src/Maomi.LLM.Runtime.Onnx/OnnxGraphInspector.cs`
- Modify: `src/Maomi.LLM.Runtime.Vision.Yolo/`, `tests/Maomi.LLM.Yolo.Tests/`, `tools/pack-runtime-modules.ps1` and `tools/test-yolo-onnxruntime-package.ps1`
- Modify: `.gitignore`, the YOLO design/support/package READMEs and fixture documentation

- [x] **Step 1: Isolate the optional native CPU backend**

Create `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` as a separate package with `Microsoft.ML.OnnxRuntime` `1.23.2`, `IsAotCompatible=false` and a dependency on the core YOLO package while keeping the public core contract unchanged. The backend abstraction may require internal implementation changes, but callers continue to use the same `YoloRuntime`/`YoloOnnxRuntime`, `YoloModel`, `YoloSession`, `YoloOptions` and `YoloBox[]` contracts. Reuse `Yolo` metadata validation, session lifecycle, preprocessing, decoding, class-aware NMS and coordinate restoration. Configure `CPUExecutionProvider`, sequential execution and all graph optimization, with up to 4 ORT intra-op threads by default (`Math.Min(4, Environment.ProcessorCount)`), 1 inter-op thread and a bounded session count. Cancellation is checked before and after the synchronous native `Run`; it cannot interrupt an in-progress native call. Do not add CUDA, DirectML, TensorRT or other GPU execution providers.

Result: the core package remains pure C#, has no ONNX Runtime dependency and retains Native AOT compatibility. The optional package owns all native ORT bindings, graph/session resources and non-AOT status.

- [x] **Step 2: Verify backend behavior and isolated package consumption**

Run ORT parity, repeated-detection, cancellation-edge, graph metadata, hash rejection, session-cap, model-close/live-session and final release tests. Pack the minimal internal closure, consume `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` from a fresh isolated net11 JIT PackageReference consumer, run a tracked synthetic fixture and verify the final process release boundary.

Result: managed and ORT results match for the synthetic fixture; invalid metadata/opset/shape/hash paths fail; admission rollback and lifecycle counters stay consistent; the isolated package consumer detects and exits after releasing the final session. No Native AOT claim is made for the optional package.

- [x] **Step 3: Produce the frozen-manifest ONNX Runtime benchmark**

Run the Release benchmark with backend `onnxruntime`, 4 ORT intra-op threads, 1 inter-op thread, 3 warmups, 20 measured calls, 10 operations per concurrency worker and worker counts 1/2. `IntraOpNumThreads=4` configures ORT only; it is not process affinity or an OS-level 4-core cap. The final report is `artifacts/yolo-benchmark/onnxruntime-v1.json`, SHA-256 `41FC378B60C777E6B9BA81F9AB05F3C96D1858FBDB1E6889D44C07D2AC00F95D`, for Microsoft Windows `10.0.26300`, X64, Intel i5-13600KF, 20 logical processors and .NET `11.0.0`.

Bus has raw ORT mean `22.81381 ms`, `Detect` mean/p50/p95 `25.0491` / `24.8179` / `26.0414 ms`, serial `39.87759174438145 ops/s`, 2-worker `55.440178384318 ops/s`, 5 boxes and 98 manifest-checked runs. Zidane has raw ORT mean `22.801895 ms`, `Detect` mean/p50/p95 `24.783795` / `24.7527` / `25.0806 ms`, serial `40.54725823494541 ops/s`, 2-worker `57.4651380556843 ops/s`, 3 boxes and 98 manifest-checked runs.

Every detection is checked against `yolo-real-model-acceptance.json`, SHA-256 `76c66686792c8cb1de1cf1ba82b2c90882fb33fe49b0eb6414b9b6b8f4ca9ed9`, not only against another repeated call. The report has sanitized basenames and allowlisted metadata. All other benchmark artifacts remain ignored, with only `onnxruntime-v1.json` narrowly unignored; no weights, images or models are committed.

- [x] **Step 4: Complete two-stage review and record the final result**

Review stage 1 covers package isolation, graph and metadata contracts, ORT session/budget lifecycle, cancellation semantics, package closure and consumer release. Review stage 2 covers frozen-manifest enforcement, report sanitization, exact benchmark fields, narrow ignore handling and public support claims. Both stages pass after corrections, and Tasks 1–11 are complete for the documented scope.

Final result: the pure C#/Native AOT core remains the default. Its corrected managed fast path with `MaxCpuConcurrency=4` is about `90 ms` ONNX, `90–100 ms Detect` and `18 ops/s` aggregate for 2 sessions, so it does not reach stable 25–30 FPS 640×640 video. The optional CPU-only ORT 1.23.2 JIT backend provides the separate approximately `25 ms Detect` baseline above. Local PyTorch is `2.6.0+cpu` and the RTX 4060 Ti was unused, so PyTorch/Ultralytics GPU or TensorRT “real-time” figures are not CPU/GPU-equivalent evidence. Dynamic shape, FP16/INT8, YOLOv10 end-to-end, segmentation, pose, OBB, GPU providers, Linux/macOS and trained YOLO11 quality remain unclaimed.
