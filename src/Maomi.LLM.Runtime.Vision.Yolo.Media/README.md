# Maomi.LLM.Runtime.Vision.Yolo.Media

Single-package convenience for encoded images, local video files, and RTSP streams. The package
adds encoded-image extensions transitively through `Maomi.LLM.Runtime.Vision.StbImageSharp` and
video sources through `Maomi.LLM.Runtime.Vision.Video.FFmpeg`.

The runtime loads verified ONNX deployment packages. It does not download models or load PyTorch
`.pt` checkpoints. Convert a local Ultralytics detection checkpoint with
`tools/model-export/export_yolo_onnx.py` before loading it with `YoloRuntime`.

```csharp
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

using var model = YoloRuntime.Load("models/yolo-onnx");

await foreach (YoloVideoEvent item in model.DetectVideoFileAsync(
    "recording.mp4",
    new FfmpegVideoOptions { MaximumWidth = 1920, MaximumHeight = 1080 }))
{
    if (item.Kind == YoloVideoEventKind.Frame)
        Render(item.Frame!);
}
```

RTSP uses live overflow behavior and reconnect options:

```csharp
var rtsp = new FfmpegRtspOptions
{
    Decoder = new FfmpegVideoOptions { MaximumWidth = 1920, MaximumHeight = 1080 },
    MaximumReconnectAttempts = 8,
};

await foreach (YoloVideoEvent item in model.DetectRtspAsync(
    new Uri("rtsp://camera.example/live"),
    rtsp,
    new YoloVideoOptions { TargetFramesPerSecond = 15 }))
{
    Handle(item);
}
```

Opening and session creation are deferred until the first `MoveNextAsync`. Each enumeration owns
one video source and one one-shot `YoloVideoSession`; the returned iterator, session, and source are
disposed in that order. The caller retains ownership of `YoloModel`.

The first public video enumeration verifies and initializes the exact host `win-x64` or `linux-x64`
precompiled FFmpeg graph from the application output. No user code, system `PATH`, FFmpeg CLI,
source build, or separate native loader call is required. Linux support is bounded to x64 glibc.

File options are copied and normalized to `Offline`; RTSP options are copied and normalized to
`Live`. The caller's `YoloVideoOptions` record is never mutated.

## Qualification boundary

The accepted evidence is separated by RID:

- [`yolo-video-win-x64`](../../docs/benchmarks/yolo-video-win-x64/README.md) includes frozen-fixture
  managed JIT/AOT paired runs, real-model managed-JIT and managed-AOT parity, first-frame,
  contention, ownership-soak, package, and Web Native AOT qualification.
- [`yolo-video-linux-x64`](../../docs/benchmarks/yolo-video-linux-x64/README.md) records the
  precompiled `.so` graph, H.264/H.265 file and 60-frame RTSP qualification, failure mapping,
  package JIT/AOT consumers, and Linux JIT/AOT benchmark evidence. Linux Web qualification is a
  separate gate.

The earlier retained Windows real-model Native AOT timeout remains diagnostic failed history; the
later complete AOT report does not erase it.
