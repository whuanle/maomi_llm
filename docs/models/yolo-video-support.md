# YOLO Video Support Design

## Document status

- Status: accepted, implemented, and qualified for the bounded `win-x64` and `linux-x64` release
  boundaries documented in [Windows qualification](../benchmarks/yolo-video-win-x64/README.md)
  and [Linux qualification](../benchmarks/yolo-video-linux-x64/README.md).
- Implementation plan: [YOLO Video Support Implementation Plan](../superpowers/plans/2026-12-20-yolo-video-support.md).
- Existing image design: [YOLO Detection Support Design](yolo-detection-support.md).
- Completed and retained: public contracts (`37cbef4`), owned frames and geometry (`a858875`), the managed queue/session pipeline (`7c7e195`), and direct-libav implementation through Task 14.
- Removed from the forward implementation: the custom `maomi_ffmpeg` C ABI scaffold from `7eac504`. It remains in history but is no longer part of the accepted payload.
- Release target: `win-x64` and x64 glibc `linux-x64`, .NET 11 managed Native AOT. Windows Web
  Native AOT is separately qualified; Linux Web is not implied by the core video result.
- macOS, Linux ARM/musl/32-bit, GPU/HW decode, and stable `25–30 FPS` remain unsupported until
  separately measured and accepted.

This document is the implementation contract. Public contracts, ownership, state transitions,
queue policy, reconnect ordering, package payload, and Native AOT boundaries are frozen here.

## Decision

Video support uses maintainer-provided FFmpeg 7.1.1 shared libraries for `win-x64` and
`linux-x64`. The runtime never downloads, builds, or discovers FFmpeg. It never launches a CLI,
never reads a system FFmpeg configuration, and never searches `PATH` for a native library.

The managed adapter calls the prebuilt libav exports directly with source-generated
`LibraryImport`. There is no repository-owned C ABI, no custom `maomi_ffmpeg` shim, no
FFmpeg.AutoGen dependency, and no CMake/Ninja/compiler/source-checkout build task. Only narrow
partial FFmpeg structures required by demux, H.264/H.265 decode, RGB24 conversion, PTS,
geometry, RTSP/TCP, and cancellation are represented in managed code. Their exact offsets,
sizes, ABI version integers, exports, and call conventions are hash-locked in the vendor lock
and checked before packaging.

The NuGet package ships the exact admitted native payload. A maintainer-only local ZIP ingest
operation populates and verifies that payload. Application developers only reference packages;
they do not download a vendor archive, run an ingest script, build FFmpeg, or install a system
FFmpeg distribution.

The architecture is:

```text
encoded image file / bytes / stream
  -> Maomi.LLM.Runtime.Vision.StbImageSharp
  -> Maomi.LLM.Image-backed ImageDecoder
  -> borrowed RGB24 YoloImage
  -> existing fused YOLO preprocess

local MP4/MKV or configured RTSP/TCP
  -> Maomi.LLM.Runtime.Vision.Video.FFmpeg
  -> exact host win-x64/linux-x64 libav payload
  -> managed IYoloVideoSource adapter
  -> exact owned RGB24 YoloVideoFrame + PTS + arrival ticks + epoch
  -> bounded sampling and queue
  -> one long-lived YoloSession per YoloVideoSession
  -> YoloBox[] in original upright display coordinates
```

`Maomi.LLM.Runtime.Vision.Video` depends directly on `Maomi.LLM.Image` because
`YoloVideoFrame.GetImageView()` returns a borrowed synchronous RGB24 `ImageView`. It does not
create an `ImageBuffer`, does not copy pixels, and does not use SkiaSharp. The existing YOLO
preprocessor remains fused: letterbox resize, channel ordering, and normalization write directly
into the model tensor. SkiaSharp is an implementation detail of `Maomi.LLM.Image` only for
encoded-image convenience.

## Scope

### First release

- `Maomi.LLM.Runtime.Vision.Video`
  - exact owned frames, `ImageView`, PTS, monotonic arrival, epoch, geometry, sampling,
    bounded ownership, `YoloVideoSession`, and statistics;
  - direct `Maomi.LLM.Image` and `Maomi.LLM.Runtime.Vision.Yolo` dependencies;
  - `net8.0`–`net11.0`, Native AOT compatible.
- `Maomi.LLM.Runtime.Vision.Video.FFmpeg`
  - MP4/MKV H.264/H.265 software decode, RGB24 conversion, rotation/SAR correction,
    bounded scaling, and RTSP/TCP reconnect;
  - direct source-generated libav interop, exact RID loader, and packaged `win-x64`/`linux-x64`
    native assets;
  - low-level video source and FFmpeg option contracts only; no model extension type;
  - `net8.0`–`net11.0`, Native AOT compatible.
- `Maomi.LLM.Runtime.Vision.Yolo.Media`
  - the separate leaf package for encoded-image, local-file, and RTSP model convenience;
  - directly references `Maomi.LLM.Runtime.Vision.Video.FFmpeg` and
    `Maomi.LLM.Runtime.Vision.StbImageSharp`.
- `Maomi.LLM.Web`
  - ordered offline upload plus NDJSON;
  - server-configured literal-IP RTSP stream jobs plus SSE replay and controlled stop.
- Supported first-release media: MP4/Matroska, H.264/H.265, software decode, local file or
  `rtsp://` over TCP.

### Unsupported boundaries

- Runtime `.pt`, TorchScript, TFLite, TensorRT, Python, PyTorch, OpenCV, FFmpeg CLI, and
  FFmpeg.AutoGen.
- HTTP/HLS, RTMP, WebRTC, `rtsps://`, redirect, arbitrary client-submitted URL, audio,
  subtitles, and attachments.
- Hardware encode/decode, transcoding, annotated video output, tracking, ReID, pose,
  segmentation, OBB, and multi-model fan-out.
- Cross-process durable replay, database queues, restart recovery, distributed workers, and
  process migration.
- macOS, Linux ARM/musl/32-bit, Web RTSP hostname resolution, and full-resolution 4K inference.
- A stable managed-AOT `25–30 FPS` claim without passed paired evidence.

### Performance boundary

Existing YOLO evidence shows whole managed `Detect` around `90–100 ms/frame`; the optional ONNX
Runtime path around `25 ms/frame` is JIT-only. Video allows Live `DropOldest` plus target FPS,
but does not reinterpret 100 ms inference as lossless 30 FPS. The first benchmark instruments
demux/decode, swscale, borrowed `ImageView` plus fused preprocess, inference, postprocess/NMS,
and queue delay separately. It publishes only measured results.

## Dependency and package graph

```text
Maomi.LLM.Image
  ↑
Maomi.LLM.Runtime.Vision.Video
  ↑
Maomi.LLM.Runtime.Vision.Video.FFmpeg
  ↑
Maomi.LLM.Runtime.Vision.Yolo.Media
  ↑                              ↑
Maomi.LLM.Web                    examples/Maomi.LLM.Yolo.Video.QuickStart

Maomi.LLM.Runtime.Vision.Yolo
  ↑                       ↑
Maomi.LLM.Runtime.Vision.Video
Maomi.LLM.Runtime.Vision.StbImageSharp -> Maomi.LLM.Image
  ↑
Maomi.LLM.Runtime.Vision.Yolo.Media
```

- Video has direct project/package references to `Maomi.LLM.Runtime.Vision.Yolo` and
  `Maomi.LLM.Image`.
- Video has no direct reference to SkiaSharp or `Maomi.LLM.Runtime.Vision.StbImageSharp`.
- The FFmpeg package references Video and never references SkiaSharp or StbImageSharp.
- `Maomi.LLM.Runtime.Vision.Yolo.Media` is the leaf convenience package. It directly
  references FFmpeg and `Maomi.LLM.Runtime.Vision.StbImageSharp`; FFmpeg, Video, Yolo, Image,
  and StbImageSharp never reference it.
- Encoded-image convenience remains in the compatibility-named StbImageSharp package, whose
  implementation uses `Maomi.LLM.Image` and exposes `YoloSession.Detect(path/bytes/stream)`.
- Consumers that reference `Yolo.Media` receive both encoded-image and FFmpeg-video convenience;
  the FFmpeg backend remains available transitively without becoming a convenience dependency.
- The Web host and quick-start project reference `Yolo.Media`; neither adds a direct encoded
  image or FFmpeg backend reference merely to reach the leaf convenience API.

## Packages, namespaces, and filenames

```text
src/Maomi.LLM.Runtime.Vision.Video/
  Maomi.LLM.Runtime.Vision.Video.csproj
  VideoContracts.cs
  VideoFrame.cs
  VideoFrameQueue.cs
  VideoFrameSampler.cs
  VideoCoordinateMapper.cs
  YoloVideoOptions.cs
  YoloVideoSession.cs
  YoloVideoStatistics.cs

src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/
  Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj
  FfmpegVideoOptions.cs
  FfmpegRtspOptions.cs
  FfmpegVideoSource.cs
  FfmpegErrors.cs
  Interop/
    AvFormatNative.cs
    AvCodecNative.cs
    AvUtilNative.cs
    SwScaleNative.cs
    AvFormatTypes.cs
    AvCodecTypes.cs
    AvFrameTypes.cs
    AvSafeHandles.cs
    FfmpegInterruptCallback.cs
    FfmpegNativeLibrary.cs
    FfmpegLinuxNativeLibrary.cs
    FfmpegLinuxElf.cs
    FfmpegAbiConstants.g.cs
  runtimes/win-x64/native/
    avformat-61.dll
    avcodec-61.dll
    avutil-59.dll
    swscale-8.dll
    swresample-5.dll
    FFMPEG-VENDOR-MANIFEST.json
  runtimes/linux-x64/native/
    libavformat.so.61
    libavcodec.so.61
    libavutil.so.59
    libswscale.so.8
    libswresample.so.5
    FFMPEG-VENDOR-MANIFEST.json
  buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets
  notices/
    FFMPEG-COPYRIGHT.txt
    FFMPEG-SOURCE-OFFER.md
    FFMPEG-LINUX-SOURCE-OFFER.md
    LGPL-3.0-or-later.txt
    GPL-3.0-or-later.txt

src/Maomi.LLM.Runtime.Vision.Yolo.Media/
  Maomi.LLM.Runtime.Vision.Yolo.Media.csproj
  YoloMediaModelExtensions.cs
  README.md

tools/video/
  ffmpeg-vendor.lock.json
  ffmpeg-vendor-linux-x64.lock.json
  ffmpeg-vendor-linux-x64.design.md
  ingest-ffmpeg-vendor.ps1
  verify-ffmpeg-vendor.ps1
  verify-ffmpeg-vendor-linux.ps1
  fixture-source-profile.json
  test-yolo-video-package.ps1
  run-yolo-video-benchmark.ps1
  run-yolo-video-soak.ps1
  qualify-yolo-video.ps1

examples/Maomi.LLM.Yolo.Video.QuickStart/
tests/Maomi.LLM.Video.Tests/
tests/Maomi.LLM.Web.Video.Tests/
benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/
```

Naming remains frozen:

- Core public namespace: `Maomi.LLM.Runtime.Models.Vision.Video`.
- FFmpeg public namespace: `Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg`.
- Direct interop namespace: `Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg.Interop`.
- `Yolo.Media` public extension namespace: `Maomi.LLM.Runtime.Models.Vision.Yolo`.
- Project/assembly retain uppercase `FFmpeg`; C# filenames/types use `Ffmpeg`.
- `Maomi.LLM.Runtime.Vision.Yolo.Media` has no separate `.Media` public namespace.
- There is no `FfmpegFileOptions`; file opening reuses `FfmpegVideoOptions` and RTSP composes it.

## Completed foundations and explicit removal

The implementation does not redo `37cbef4`, `a858875`, or `7c7e195`.

The first new video implementation task removes every committed custom-shim artifact from
`7eac504`:

- `Interop/FfmpegNativeMethods.cs`;
- `Interop/FfmpegNativeTypes.cs`;
- `Interop/FfmpegSafeHandle.cs`;
- `native/CMakeLists.txt`;
- `native/include/maomi_ffmpeg.h`;
- `native/src/maomi_ffmpeg.c`;
- `native/tests/CMakeLists.txt`;
- `native/tests/maomi_ffmpeg_layout_probe.c`;
- `tests/Maomi.LLM.Video.Tests/FfmpegAbiTests.cs`;
- `tools/video/test-ffmpeg-abi.ps1`;
- the `--abi` dispatch in `tests/Maomi.LLM.Video.Tests/Program.cs`.

The same forward task deletes only these obsolete untracked/ignored paths after verifying each
resolved path is inside the repository:

- `.task5-probe/linux-image-benchmark.tar.gz`;
- `.task5-probe/linux-image-src.tar.gz`;
- `.task5-probe/xprobe/`;
- `artifacts/ffmpeg-abi/`;
- `artifacts/ffmpeg-abi-dev/`;
- `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/bin/`;
- `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/obj/`;
- `tests/Maomi.LLM.Video.Tests/bin/`;
- `tests/Maomi.LLM.Video.Tests/obj/`.

It does not reset, amend, or revert history. No later task recreates a custom C/C++ ABI or a
FFmpeg source build.

## Public runtime contracts

### Time and geometry

```csharp
namespace Maomi.LLM.Runtime.Models.Vision.Video;

public readonly record struct YoloVideoTimestamp(
    long RawValue,
    long EpochValue,
    int TimeBaseNumerator,
    int TimeBaseDenominator)
{
    public double SecondsFromEpoch =>
        (double)EpochValue * TimeBaseNumerator / TimeBaseDenominator;
}

public readonly record struct YoloVideoGeometry(
    int EncodedWidth,
    int EncodedHeight,
    int DisplayWidth,
    int DisplayHeight,
    int DecodedWidth,
    int DecodedHeight,
    int StrideBytes,
    int RotationDegrees,
    int SampleAspectRatioNumerator,
    int SampleAspectRatioDenominator)
{
    public long PixelExtentBytes =>
        (long)(DecodedHeight - 1) * StrideBytes + (long)DecodedWidth * 3;
}

public readonly record struct YoloVideoFrameInfo(
    long SequenceNumber,
    long ConnectionEpoch,
    YoloVideoTimestamp? PresentationTimestamp,
    long MonotonicArrivalTicks,
    YoloVideoGeometry Geometry);

public sealed record YoloVideoSourceInfo(
    YoloVideoGeometry Geometry,
    long MaximumFrameBytes,
    double? NominalFramesPerSecond,
    TimeSpan? Duration);
```

`SequenceNumber` is monotonic from `1` within one `ProcessAsync`; reconnect does not reset it.
`ConnectionEpoch` starts at `0` and increments after each successful reconnect.
`MonotonicArrivalTicks` comes from `Stopwatch.GetTimestamp()` when the source has a completed
owned frame ready to hand off. It is not UTC and is not derived from PTS.

`MaximumFrameBytes` is the maximum exact visible owner capacity. It covers both
`PixelExtentBytes` and `owner.Memory.Length`. Hidden allocator retained storage is not part of
the logical byte cap and is measured separately by working-set/retained-memory gates.

### Owned frame and borrowed image view

```csharp
using Maomi.LLM.Image;

public sealed class YoloVideoFrame : IDisposable
{
    public YoloVideoFrameInfo Info { get; }
    public ReadOnlyMemory<byte> Pixels { get; }
    public long Length { get; }

    public ImageView GetImageView();

    public static YoloVideoFrame CreateOwned(
        YoloVideoFrameInfo info,
        IMemoryOwner<byte> owner,
        int pixelLength);

    public void Dispose();
}
```

`GetImageView()` is synchronous because `ImageView` is a borrowed ref struct. It returns
`ImagePixelFormat.Rgb24` with decoded width, decoded height, and the exact frame stride. It
returns the pool owner span directly; it creates neither `ImageBuffer` nor a pixel copy. The
caller must finish using the view in the same synchronous scope and before frame disposal.
Calling `GetImageView()` after disposal throws `ObjectDisposedException`.

`IMemoryOwner<byte>` remains the only public owner contract:

1. The owner is exclusive before `CreateOwned`; successful construction permanently transfers
   it to the frame.
2. The factory validates exact `owner.Memory.Length == pixelLength ==
   info.Geometry.PixelExtentBytes`, RGB24 extent, stride, positive dimensions, 4K bounds,
   rotation, SAR, and PTS shape. On any failure it disposes the owner before throwing.
3. `Dispose` atomically exchanges the owner and invokes the underlying owner exactly once.
4. `Length` is the exact exposed owner capacity and drives queue/session byte accounting.
5. Once disposed, `Pixels` is empty and `Info` remains readable, but pixel access is invalid.
6. `YoloVideoFrameResult` contains metadata and boxes only, never pixels, owner, `ImageBuffer`,
   `ImageView`, or `YoloImage`.

The FFmpeg adapter rents an exact visible slice backed by pooled storage. A larger internal
array is allowed only when the public owner `Memory.Length` is exactly the requested visible
extent. Allocator retained storage is evaluated independently in benchmark/package evidence.

### Fused YOLO preprocessing

The session's synchronous frame helper obtains the view and passes its borrowed span into the
existing `YoloImage`/`YoloPreprocessor` path without materializing another image object:

```csharp
ImageView view = frame.GetImageView();
var image = new YoloImage(
    view.Pixels,
    view.Width,
    view.Height,
    view.StrideBytes);
YoloBox[] decodedBoxes = _detectionSession.Detect(in image, options.Detection,
    cancellationToken);
```

`YoloPreprocessor` still performs letterbox bilinear sampling and normalization directly into
the inference tensor. There is no `ImageResizer`, `ImageProcessor.Letterbox`, `ImageConverter`,
or `ImageTensorBuffer` call in the video hot path.

### Source read result

```csharp
public enum YoloVideoReadKind
{
    Frame,
    Connected,
    Reconnecting,
    Reconnected,
    EndOfStream
}

[JsonConverter(typeof(JsonStringEnumConverter<YoloVideoReconnectReason>))]
public enum YoloVideoReconnectReason
{
    None,
    NetworkIo,
    ReadTimeout,
    OpenTimeout,
    EndOfStream
}

public readonly record struct YoloVideoSourceTransition(
    YoloVideoReadKind Kind,
    long ConnectionEpoch,
    int Attempt,
    YoloVideoReconnectReason Reason,
    TimeSpan RetryDelay);

public sealed class YoloVideoReadResult
{
    private YoloVideoReadResult(
        YoloVideoReadKind kind,
        YoloVideoFrame? frame,
        YoloVideoSourceTransition? transition);

    public YoloVideoReadKind Kind { get; }
    public YoloVideoFrame? Frame { get; }
    public YoloVideoSourceTransition? Transition { get; }

    public static YoloVideoReadResult FromFrame(YoloVideoFrame frame);
    public static YoloVideoReadResult FromTransition(
        YoloVideoSourceTransition transition);
    public static YoloVideoReadResult EndOfStream { get; }
}

public interface IYoloVideoSource : IAsyncDisposable
{
    YoloVideoSourceInfo Info { get; }
    ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default);
}
```

Only `Frame` contains a frame, only connected/reconnecting/reconnected contains a transition,
and EOF contains neither. The factories reject `FromFrame(null)` and transition kinds `Frame` or
`EndOfStream`. The private constructors make `default` `null`, not a fake frame result. A null or
invalid result received by the session is a `ContractViolation/false` and any uniquely owned
frame is released.

One active `ReadAsync` is allowed. A concurrent second read throws `InvalidOperationException`.

### Source failures

```csharp
public enum YoloVideoSourceError
{
    InvalidArgument,
    AbiMismatch,
    InvalidState,
    IoError,
    AuthenticationError,
    Unsupported,
    UnsupportedFormatChange,
    FormatError,
    DecodeError,
    Timeout,
    LimitExceeded,
    InternalError,
    ContractViolation,
    ReconnectAttemptsExceeded
}

public class YoloVideoSourceException : Exception
{
    public YoloVideoSourceError Error { get; }
    public bool IsRetryable { get; }
    public YoloVideoSourceException(
        YoloVideoSourceError error,
        bool isRetryable);
}
```

The exact message is `Yolo video source error: <Error>; retryable=<IsRetryable>.`. Public
diagnostics never include paths, URIs, credentials, queries, owner content, or native text.

### Options, events, and session API

```csharp
public enum YoloVideoMode { Offline, Live }
public enum YoloVideoOverflowPolicy { Block, DropOldest }

public sealed record YoloVideoOptions
{
    public YoloVideoMode Mode { get; init; } = YoloVideoMode.Offline;
    public YoloOptions Detection { get; init; } = new();
    public double? TargetFramesPerSecond { get; init; }
    public int MaximumQueuedFrames { get; init; } = 1;
    public long MaximumOwnedBytes { get; init; } = 32L << 20;
    public TimeSpan MaximumFrameAge { get; init; } =
        TimeSpan.FromMilliseconds(750);

    public YoloVideoOverflowPolicy OverflowPolicy => Mode switch
    {
        YoloVideoMode.Offline => YoloVideoOverflowPolicy.Block,
        YoloVideoMode.Live => YoloVideoOverflowPolicy.DropOldest,
        _ => throw new ArgumentOutOfRangeException(nameof(Mode))
    };
}

public sealed record YoloVideoFrameResult(
    YoloVideoFrameInfo Frame,
    YoloBox[] Boxes,
    TimeSpan QueueDelay,
    TimeSpan ProcessingDuration,
    TimeSpan DetectDuration,
    long FramesDroppedBefore);

public enum YoloVideoEventKind { Frame, Transition }

public sealed class YoloVideoEvent
{
    public YoloVideoEventKind Kind { get; }
    public YoloVideoFrameResult? Frame { get; }
    public YoloVideoSourceTransition? Transition { get; }

    public static YoloVideoEvent FromFrame(YoloVideoFrameResult frame);
    public static YoloVideoEvent FromTransition(
        YoloVideoSourceTransition transition);
}

public sealed record YoloVideoStatistics(
    long FramesRead,
    long FramesSelected,
    long FramesProcessed,
    long FramesDroppedByRate,
    long FramesDroppedByQueue,
    long FramesDroppedByAge,
    long FramesDroppedByReconnect,
    long DecodeFailures,
    long ReconnectAttempts,
    long Reconnects,
    int CurrentOwnedFrames,
    long CurrentOwnedBytes,
    int PeakOwnedFrames,
    long PeakOwnedBytes);

public sealed class YoloVideoSession : IAsyncDisposable
{
    public static YoloVideoSession Create(YoloModel model);
    public YoloVideoStatistics Statistics { get; }
    public IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
        IYoloVideoSource source,
        YoloVideoOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default);
    public ValueTask DisposeAsync();
}

public static class YoloVideoModelExtensions
{
    public static YoloVideoSession CreateVideoSession(this YoloModel model);
}
```

Offline always means `Block`; Live always means `DropOldest`. There is no `DropNewest` or
caller-set overflow policy. `MaximumQueuedFrames` counts waiting queue slots; the effective
owner-frame cap is `MaximumQueuedFrames + 1`. `QueueDelay` excludes detect; `DetectDuration`
covers the whole public `YoloSession.Detect`; `ProcessingDuration` starts when the consumer
receives the frame and ends after Detect and coordinate mapping. It includes no source decode or
queue wait and exposes no preprocess/inference/postprocess phase.

`YoloVideoEvent` remains a private-constructor sealed reference union with the same strict
factory negatives as `YoloVideoReadResult`. A consumer interested only in inference continues
on `Kind != Frame`. Normal EOF and faults do not synthesize terminal event members.

## Ownership, state, and teardown

### `YoloVideoSession` lifecycle

```text
Ready -> Processing | Disposing
Processing -> Completed | Faulted | Disposing
Completed -> Disposing
Faulted -> Disposing
Disposing -> Disposed | DisposeFailed
```

- Only the first `MoveNextAsync` changes `Ready` to `Processing`; constructing an async
  enumerable does not consume the session.
- A second iterator, second process iteration, or any process on a non-ready session throws
  `InvalidOperationException`.
- EOF, source fault, and caller cancellation do not automatically dispose the underlying
  `YoloSession`.
- The first `DisposeAsync` creates one cleanup task shared by all concurrent callers. Terminal
  state is `Disposed` or `DisposeFailed` only.

### Owner split

- `YoloVideoSession` borrows `IYoloVideoSource`; it never calls source `DisposeAsync`.
- On a returned frame, the session owns the frame until rate, age, epoch, queue, Detect,
  cancellation, fault, or disposal releases it.
- Before a frame is returned, the source owns it. Transition and EOF results own no frame.
- Convenience cleanup order is iterator -> video session -> owned source -> caller-owned model.
  Model disposal is the caller's final step after helper enumeration completes. Conformance
  tests instrument that exact order; the video session itself continues to borrow, and never
  dispose, its source.

### Busy `YoloSession` and cleanup order

1. Atomically enter `Disposing` and reject new processing.
2. Cancel the linked lifecycle token.
3. Wait for the unique producer to leave `ReadAsync`; producer finally releases any handoff
   frame and completes its writer.
4. Wait for the active synchronous processing marker, including full Detect, display mapping,
   and active-frame dispose.
5. Drain and dispose every queued and transition-held frame.
6. Verify owned frame/byte accounting is zero.
7. With `YoloSession` known idle, call `YoloSession.Dispose()` exactly once.
8. Publish `Disposed`; publish `DisposeFailed` if the shared cleanup faulted.

A busy `YoloSession` exception is an implementation defect and is never swallowed, retried, or
hidden by fire-and-forget cleanup.

### No owned frame across iterator yield

The async iterator synchronously calls a helper that performs `GetImageView`, fused preprocess,
whole Detect, mapping, and frame disposal in its `finally`, then returns only
`YoloVideoFrameResult`. The iterator yields after the frame and borrowed view are unreachable.
Every normal EOF, source fault, caller cancellation, consumer break, and iterator disposal uses
one finalizer path for producer wait, queue drain, and accounting.

## Queue, sampling, reconnect, and clocks

### Total ownership cap

The effective frame cap is `MaximumQueuedFrames + 1`. `MaximumOwnedBytes` is the sum of exact
visible owner lengths for producer handoff, queued frames, and the current Detect frame. Before
`ReadAsync`, the producer reserves one frame credit and `source.Info.MaximumFrameBytes`; after a
Frame result it validates and replaces the conservative charge with the frame's exact `Length`.
Transition/EOF immediately returns the reservation.

Validation is:

- `MaximumQueuedFrames` in `1..(int.MaxValue - 1)`;
- `MaximumOwnedBytes >= 1`;
- Live `MaximumFrameAge > 0`;
- finite positive target FPS;
- `source.Info.MaximumFrameBytes > 0` and no greater than `MaximumOwnedBytes`.

Oversized or inconsistent returned owners are disposed immediately and produce
`ContractViolation/false`; Block never waits on an impossible byte reservation.

### Offline Block

- No implicit queue drop; demux/decode output order is preserved.
- Producer waits while count or byte capacity is full and performs no extra source read or RGB
  allocation for another frame.
- Target FPS produces explicit `FramesDroppedByRate`; sequence gaps are allowed only there.
- EOF is observed after all admitted frames drain.
- `FramesProcessed + FramesDroppedByRate == FramesRead`; queue/age/reconnect drops are zero.

### Live DropOldest

- Exactly one queued plus one in-flight frame is the default.
- With no free credit, the oldest queued frame is disposed and counted as queue-dropped before
  a source read. An active Detect is never preempted or disposed.
- A frame older than `MaximumFrameAge` is disposed before Detect.
- Rate, queue, age, and reconnect counters remain independent.

### Reconnect transition order

Offline emits `Connected`, frame results, and EOF only. Live emits in this exact lower-level order:

```text
Frame(old epoch)
  -> Reconnecting(old epoch, attempt=N)
  -> Reconnecting(old epoch, attempt=N+1)
  -> Reconnected(new epoch, attempt=N+1)
  -> Frame(new epoch)
```

Receiving `Reconnecting` immediately invalidates the old epoch, resets its sampler, drains and
disposes all old-epoch queued frames, suppresses the active old-epoch result if not already
committed, and only then publishes the transition. A new epoch frame cannot precede its
`Reconnected`. Codec/geometry changes produce `UnsupportedFormatChange/false` without retry.

`ReconnectAttempts` increments for each new open attempt; `Reconnects` increments only after
successful open/probe. EOF, normal fault, and cancellation do not synthesize session terminal
events. Web maps source transitions and iterator completion itself.

### Deterministic target-FPS sampler

Target FPS is converted once from the invariant round-trip decimal into an exact rational and
immutable interval. No ongoing `double` arithmetic, nominal source FPS, or clock drift is used.
Every epoch starts an independent sampler.

1. The first admitted frame selects PTS mode if it has PTS; otherwise Stopwatch-arrival mode.
2. PTS mode requires every later frame to have the identical time base and strictly increasing
   `EpochValue`. Arrival mode requires no PTS and nondecreasing arrival ticks.
3. Mixed clocks, missing PTS, duplicate/backward PTS, time-base changes, and arrival rollback
   dispose the frame and fail `FormatError/false` when target FPS is configured.
4. The first frame selects slot `0`. Later selection uses exact `floor((position-origin)/interval)`
   and `nextSlot`; gaps are carried without burst or origin reset.
5. `FramesDroppedByRate` counts real source frames, not skipped mathematical slots.

Without target FPS, mixed PTS and continuity anomalies are diagnostics only and pass through;
structural timestamp validation by `CreateOwned` still applies. Age always uses monotonic
arrival, never PTS.

### PTS and age semantics

Offline 64-bit PTS is checked against the first raw PTS and represented as a nonwrapping epoch
value. RTSP treats the RTP timestamp as 32-bit modulo and computes a signed nearest delta in
`[-2^31, 2^31-1]`; multiple wraps accumulate into a 64-bit epoch value. Overflow is permanent
format/timestamp failure. Reconnect allocates fresh unwrap state and the new first PTS is epoch
`0`.

Queue delay and age use
`Stopwatch.GetElapsedTime(frame.MonotonicArrivalTicks, Stopwatch.GetTimestamp())`. `DateTimeOffset`
and PTS are never used as hot-path age clocks.

## Geometry and coordinate invariant

The adapter returns upright, square-pixel, display-aspect RGB24. `YoloSession` detects in that
buffer, and the mapper only scales upright decoded boxes into `DisplayWidth/DisplayHeight`; it
never rotates again.

Default decode limits are `1920×1080` and `16 MiB`. The adapter applies a uniform, no-crop scale
before returning a frame:

```text
decodedWidth <= MaximumWidth
decodedHeight <= MaximumHeight
(decodedHeight - 1) * stride + decodedWidth * 3 <= MaximumFrameBytes
stride >= decodedWidth * 3
```

Display dimensions are computed by applying positive SAR before rotation. A 90/270 rotation swaps
the corrected dimensions; rational multiplication rounds ties-to-even and must produce a
positive representable integer.

For `720×480`, SAR `3:2`, rotation `90°`, the SAR-corrected plane is `1080×480`, rotated display
is `480×1080`. If decoded to `240×540`, a decoded box `(60,135,80,90)` maps once to
`(120,270,160,180)` using `DisplayWidth/DecodedWidth` and `DisplayHeight/DecodedHeight`.

## FFmpeg public source contract

```csharp
namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed record FfmpegVideoOptions
{
    public int MaximumWidth { get; init; } = 1920;
    public int MaximumHeight { get; init; } = 1080;
    public long MaximumFrameBytes { get; init; } = 16L << 20;
    public int DecoderThreads { get; init; } = 1;
    public TimeSpan OpenTimeout { get; init; } = TimeSpan.FromSeconds(10);
    public TimeSpan ReadTimeout { get; init; } = TimeSpan.FromSeconds(5);
    public long MaximumProbeBytes { get; init; } = 5_000_000;
    public TimeSpan MaximumAnalyzeDuration { get; init; } =
        TimeSpan.FromSeconds(5);
}

public sealed record FfmpegRtspOptions
{
    public FfmpegVideoOptions Decoder { get; init; } = new();
    public TimeSpan InitialReconnectDelay { get; init; } =
        TimeSpan.FromMilliseconds(250);
    public TimeSpan MaximumReconnectDelay { get; init; } =
        TimeSpan.FromSeconds(5);
    public int MaximumReconnectAttempts { get; init; } = 8;
    public bool ApplyJitter { get; init; } = true;
}

public sealed class FfmpegVideoSource : IYoloVideoSource
{
    public static ValueTask<FfmpegVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions? options = null,
        CancellationToken cancellationToken = default);

    public static ValueTask<FfmpegVideoSource> ConnectRtspAsync(
        Uri uri,
        FfmpegRtspOptions? options = null,
        CancellationToken cancellationToken = default);
}

public sealed class FfmpegVideoException : YoloVideoSourceException
{
    public int NativeStatus { get; }
    public FfmpegVideoException(
        int nativeStatus,
        YoloVideoSourceError error,
        bool isRetryable);
}
```

The FFmpeg exception message remains
`FFmpeg video source error: <Error>; nativeStatus=<NativeStatus>; retryable=<IsRetryable>.`.
`NativeStatus` is the opaque signed libav error integer; it is not a custom shim status.

Validation occurs before a native call:

| Option | Valid range/relation |
| --- | --- |
| `MaximumWidth` | `1..4096` |
| `MaximumHeight` | `1..2160` |
| `MaximumFrameBytes` | `3..(16 MiB)` |
| `DecoderThreads` | `1..64` |
| `OpenTimeout` | `1 ms..5 min`, whole milliseconds |
| `ReadTimeout` | `1 ms..5 min`, whole milliseconds |
| `MaximumProbeBytes` | `1 KiB..64 MiB` |
| `MaximumAnalyzeDuration` | `1 ms..30 s`, whole milliseconds |
| `InitialReconnectDelay` | `1 ms..5 s`, whole milliseconds |
| `MaximumReconnectDelay` | `1 ms..5 s`, >= initial, whole milliseconds |
| `MaximumReconnectAttempts` | `1..1000` |

Time conversion uses checked `Ticks / TicksPerMillisecond`, never `TotalMilliseconds`.
Validation failure is an `ArgumentException` and creates no native context. RTSP is forced to
TCP, and both managed and native protocol options reject non-`rtsp://`, redirect, and protocol
switch. Path/URI/credentials/query never enter exceptions, events, or metric labels.

## Direct libav adapter and Native AOT interop

### Narrow imported surface

The adapter imports only the functions needed for one of the supported operations. There are no
auto-generated bindings for unrelated libav APIs.

- `avutil-59`: version/identity, dictionary set/free, exact error text, frame allocation/free/unref,
  display-matrix rotation, interrupt-callback data, and option setting.
- `avformat-61`: network initialization, format context allocation/free, `avformat_open_input`,
  `find_stream_info`, `find_best_stream`, `read_frame`, and `close_input`.
- `avcodec-61`: version, decoder lookup, codec context allocation/free,
  `parameters_to_context`, `open2`, packet allocation/free/unref, `send_packet`, and
  `receive_frame`.
- `swscale-8`: version, scaler context allocation/free, and `sws_scale`.

Exports are declared individually with `LibraryImport`, the host C `cdecl` convention, explicit
unmanaged calling conventions, UTF-8 byte buffers where strings cross the boundary, and no dynamic
marshalling. Linux loader-specific imports pin `libc`/`libdl.so.2`. The project enables Native AOT
compatibility and does not use `DllImport` or runtime code generation.

### Pinned partial layout

The vendor ABI identity pins FFmpeg 7.1.1 and the exact shared-library ABI majors:
`avformat-61`, `avcodec-61`, `avutil-59`, `swscale-8`, and `swresample-5`.
`ffmpeg-vendor.lock.json` and `ffmpeg-vendor-linux-x64.lock.json` separately record the packed API
versions, source/configure identity, exports, hashes, and every required field offset and size for
these partial managed structures:

- `AVRational` and `AVIOInterruptCB`;
- `AVFormatContext`: `interrupt_callback`, stream array, stream count, and format flags;
- `AVStream`: codec parameters, time base, start/duration, average frame rate, and side data;
- `AVCodecParameters`: codec type/id, pixel format, width, height, and SAR;
- `AVPacket`: data, size, stream index, PTS/DTS/duration, and flags;
- `AVFrame`: data and line-size arrays, width, height, pixel format, PTS,
  best-effort timestamp, duration, keyframe flag, and SAR;
- `AVCodecContext`: only fields required to apply decoder thread count, time base, and SAR;
- the display-matrix side-data view used by the approved 7.1.1 ABI.

`FfmpegAbiConstants.g.cs` is produced by maintainer ingest, committed with the exact offsets, and
not regenerated by consumer builds. Managed tests assert `Marshal.SizeOf`/`Marshal.OffsetOf`
against every locked value. Real H.264/H.265 fixtures then exercise every field used by the
adapter. Any version, layout, export, or capability mismatch fails as `AbiMismatch` before use.

The following remains forbidden: a full FFmpeg struct mirror, an AutoGen-style broad binding,
callbacks to managed code from non-AOT marshalling, or a managed assumption that native type
layout follows a platform ABI without an exact lock entry.

### Safe lifetime and hard cancellation boundary

Every libav owner is represented by a specialized `SafeHandle`. Source cleanup is still
`Open -> Disposing -> Disposed | DisposeFailed`, with one shared cleanup task:

1. reject a new `ReadAsync`;
2. set the `AVIOInterruptCB` cancellation state;
3. wait for the active `avformat_open_input`/`av_read_frame`/decoder call to return;
4. with no active call, unref/free packet, frame, scaler, codec, dictionary, and format contexts
   in reverse creation order;
5. only then publish completion and release the source/session/model capacity lease.

The unmanaged interrupt callback is a source-generated AOT-safe `[UnmanagedCallersOnly]` cdecl
function. It only reads an atomic flag or monotonic deadline associated with the exact source
context. It does not call managed exceptions or allocate. There is no custom native cancel DLL.

Cancellation is cooperative, not preemption. DNS, OS sockets, drivers, and an already-running
decoder/scaler call can outlive the cancellation request. `DisposeAsync` waits for actual return
and never claims release early. There is no managed thread abort.

### Native library resolution

The transitive package target copies only the selected host RID to `runtimes/<rid>/native/`.
`FfmpegNativeLibrary` dispatches to the Windows loader or `FfmpegLinuxNativeLibrary`; neither path
discovers another RID or falls through to an ordinary system-library search.

Both loaders first require the host RID, exact manifest, case-sensitive file set, byte lengths, and
SHA-256. Windows validates the locked PE dependency graph and loads the exact admitted handles.
Linux locks the exact five SO files and manifest, validates ELF/SONAME/`DT_NEEDED`/dynamic export
counts, loads through `/proc/self/fd/N`, canonicalizes the `dladdr` path through the locked
descriptor, and verifies every admitted mapping is under the exact RID root. The Linux path then
uses the assembly import resolver only for the already-loaded logical and SONAME handles.

The loader never probes `PATH`, never uses a system FFmpeg search, and never tries an alternate
RID. A package, manifest, hash, ELF/PE graph, path, or export mismatch throws redacted
`AbiMismatch/false` before source use. Package consumers require every published native module to
be in the selected RID root with the locked bytes and require the other RID to be absent.

### Direct libav outcome mapping

Normal `AVERROR(EAGAIN)` and `AVERROR_EOF` on codec send/receive are state-machine control, not
exceptions. The adapter drains decoded frames before the next packet and continues until a frame
or source EOF is reached.

| libav outcome | Managed outcome |
| --- | --- |
| Success | open/source-info or owned frame |
| demux EOF, file | `YoloVideoReadResult.EndOfStream` |
| demux EOF, RTSP | `Reconnecting(EndOfStream)` while attempts remain |
| `EAGAIN` | retry the proper send/receive side without reading another source frame |
| `EACCES`/approved RTSP authentication status | `AuthenticationError`, terminal |
| `EIO`, socket reset, RTSP transport failure | reconnect for RTSP, terminal file `IoError` |
| deadline/cancel callback due to caller | `OperationCanceledException` |
| deadline/cancel callback due to timeout | `Timeout`; RTSP may reconnect |
| unsupported protocol/codec/pixel/geometry | `Unsupported`, terminal |
| malformed container/SDP/timestamp | `FormatError`, terminal |
| decoder error | `DecodeError`, terminal |
| resource/size/probe/metadata limit | `LimitExceeded`, terminal |
| missing export, ABI/layout/version mismatch | `AbiMismatch`, terminal |
| unclassified libav error | `InternalError`, terminal |

Exhausted reconnect throws `FfmpegVideoException(lastStatus,
YoloVideoSourceError.ReconnectAttemptsExceeded, false)`. The session does not invent a terminal
event. All public messages remain stable and redacted.

## Public convenience extensions

The `Maomi.LLM.Runtime.Vision.Yolo.Media` NuGet package exposes the following high-level model
extensions. The FFmpeg package exposes only the low-level source and options; it has no model
extension type.

```csharp
namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloMediaModelExtensions
{
    public static IAsyncEnumerable<YoloVideoEvent>
        DetectVideoFileAsync(
            this YoloModel model,
            string path,
            FfmpegVideoOptions? ffmpegOptions = null,
            YoloVideoOptions? videoOptions = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default);

    public static IAsyncEnumerable<YoloVideoEvent>
        DetectRtspAsync(
            this YoloModel model,
            Uri uri,
            FfmpegRtspOptions? ffmpegOptions = null,
            YoloVideoOptions? videoOptions = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default);
}
```

The extension package owns each source and one-shot video session, opens the source only when the
iterator starts, and forwards every frame or source transition event without filtering. File
convenience normalizes the copied options to `Offline`; RTSP convenience normalizes the copied
options to `Live`. It never mutates either caller-owned options record. The copied video options
force the corresponding derived overflow policy rather than adding an override.

In each iterator `finally`, cleanup disposes the active async iterator first, then the video
session, then the source. The model remains caller-owned and is disposed last by the caller. A
failure before an iterator exists skips that step; a partially constructed source/session also
skips resources that were not acquired. All acquired resources still run cleanup on EOF,
iterator break, cancellation, source fault, or iterator disposal. The one-shot session continues
to borrow the source: it never disposes it. Teardown-order tests record the observable sequence
`iterator -> video session -> source -> model`, without moving model disposal into the helper.

The extensions are the convenience path. Callers do not assemble P/Invoke declarations, libav
handles, queue logic, source/session cleanup, or pixel ownership. Early `break`, cancellation,
source fault, and consumer iterator disposal all run the cleanup path. Low-level callers use
`CreateVideoSession().ProcessAsync(source, ...)` for direct source/session control or custom
source behavior; they receive the same `YoloVideoEvent` union.

Encoded image convenience is unchanged and remains available through the
`Maomi.LLM.Runtime.Vision.StbImageSharp` compatibility package, implemented by
`Maomi.LLM.Image`:

```csharp
using var imageSession = model.CreateSession();
IReadOnlyList<YoloBox> boxes = imageSession.Detect("photo.jpg");
```

## RTSP reconnect and hard cancellation limits

- RTSP transport is TCP.
- Reconnect delay is capped exponential: `delay(N) = min(initial * 2^(N-1), maximum)` with
  `N >= 1`.
- With jitter enabled, wait an inclusive whole-millisecond range
  `[floor(delay/2), delay]`; deterministic tests inject seed/time.
- I/O, open/read timeout, and clean network EOF retry. Authentication, unsupported, malformed,
  limit, decode, and caller cancellation do not retry.
- Each attempt allocates fresh libav contexts after the previous attempt has completed cleanup.
- Initial open is `Connected(attempt=0)` and does not count as reconnect. The first retry is
  attempt `1`; a successful `Reconnected` retains that attempt.
- A success followed by the first accepted new frame resets the consecutive failure streak.
- The default retry limit is `8`; range is `1..1000`.

Web accepts only configured literal IPv4 dotted-decimal or bracketed IPv6 `rtsp://` URIs. It
rejects hostname, IPv6 zone, redirect, and client-submitted raw URI. Direct package consumers may
explicitly provide hostnames and accept DNS responsibility.

## Web integration

### Offline upload admission

```text
POST /v1/vision/video/detect?model=<id>&targetFps=<optional>
Accepts: video/mp4 or video/x-matroska
Response: application/x-ndjson
```

Admission and teardown order is fixed:

1. route and authentication; no unauthenticated body read;
2. query, content type, model, and access validation;
3. reserve upload slot, global upload capacity, and per-model access lease in order, returning
   `429` and rolling back on contention;
4. reserve disk bytes: known length or full `512 MiB` ceiling for chunked input; `429` on logical
   reservation failure and `507` on physical protection failure;
5. set only this request's max body size to `512 MiB`;
6. copy bounded `64 KiB` chunks into a host-owned random `CreateNew` file;
7. after close and complete body, create source/session and process.

Defaults are at most two uploads, `1 GiB` upload disk reservation, existing global
`512 MiB`/four YOLO sessions, and one shared per-model photo/video gate. A successful read
resets a `15 s` no-progress deadline; the full copy wall deadline is `10 min`. Limit is `413`;
timeouts are `408`; `RequestAborted` only cleans up.

### Offline events and cleanup

Only frame events emit NDJSON frame lines. Normal EOF emits exactly one lowercase `complete`
line with every statistics property. A post-header decode/process fault emits exactly one
`error` line and no second completion. Cancellation/connection loss performs cleanup without a
synthetic JSON terminal event.

Cleanup closes streams, cancels/waits producer and iterator, disposes video session/source,
validates path containment, deletes the temp file, and releases disk/model/upload capacity in
reverse order. A delete failure is an explicit degraded cleanup diagnostic and never returns a
path to the client.

### Configured live stream contract

`MAOMI_YOLO_VIDEO_SOURCES` points to a server-owned JSON file. Its exact root member is
`sources`; it contains unique IDs, existing models, literal-IP `rtsp://` URIs, target FPS, age,
timeouts, retry options, and jitter. Unknown root and nested source members are disallowed and
invalid redirect/hostname configuration is rejected at startup.

| Method | Path | Access |
| --- | --- | --- |
| `POST` | `/admin/vision/streams` | admin; `202` queued job |
| `GET` | `/admin/vision/streams` | admin; state only, never URI |
| `DELETE` | `/admin/vision/streams/{jobId}` | admin; drain/terminal response |
| `GET` | `/v1/vision/streams/{jobId}/events` | API/admin; SSE |

At most two active jobs run. A configured stream reserves the existing `YoloSession` budget
before `202 Queued`; there is no unreserved ghost job. Up to eight SSE subscribers per job and
16 process-wide do not reserve extra model sessions. Slow subscribers never backpressure
inference.

### Job states, stop, and limits

```text
Queued -> Starting -> Running
Running -> Reconnecting -> Running
Queued|Starting|Running|Reconnecting -> Stopping
Queued|Starting|Running|Reconnecting -> Failed
Stopping -> StopDeadlineExceeded
Stopping|StopDeadlineExceeded -> Stopped|LimitExceeded|Cancelled|Failed
```

`YoloVideoJobState` also remains a JSON string enum:
`Queued, Starting, Running, Reconnecting, Stopping, StopDeadlineExceeded, Stopped,
LimitExceeded, Cancelled, Failed`.

Jobs have the first-trigger latch `Stop`, `Limit`, or `Cancel` in one coordinator critical
section. Unexpected worker/teardown failure overrides the intent with `Failed`. A job limit is
`108,000` processed frames or one hour from `Queued` creation. A limit never publishes terminal
state before actual teardown.

DELETE enters `Stopping`, cancels, and waits at most `15 s`:

- terminal teardown: `200` with exact terminal DTO;
- deadline still active: `202` with `StopDeadlineExceeded` and resources still held;
- unknown/evicted: `404`.

Every DELETE acquires the same coordinator latch and joins the existing stop/teardown task. It
never creates a second worker, cancellation, or teardown task. Repeated DELETE cannot replace
the first `Stop`, `Limit`, or `Cancel` trigger:

- a retained terminal record returns `200` with the unchanged exact terminal DTO;
- a record still in `Stopping` remains `Stopping` during the shared wait and returns the same
  `200`/`202` result as the first waiter once the deadline or teardown is reached;
- a record in `StopDeadlineExceeded` returns `202` with that unchanged state and still-retained
  resources;
- a limit-triggered or cancel-triggered job cannot be relabeled `Stopped` by DELETE;
- teardown failure still overrides all retained stop intents with `Failed`.

Native cancellation is cooperative. Repeated DELETE is not a managed abort mechanism.

`StopDeadlineExceeded` is nonterminal. It must not release worker, active job/session count,
model lease, or capacity. Native work eventually exits and maps the retained first trigger to
terminal `Stopped`, `LimitExceeded`, or `Cancelled`; teardown failure maps to `Failed`.

Hosted service registration is model then video. Shutdown therefore runs video first: close
intake, cancel all jobs, await true teardown, then stop the model service. The host shutdown
timeout is infinite and a live cooperative native call cannot be cut short by a 30-second host
deadline.

### Wire DTOs and SSE

The following shapes are frozen. Members serialize in lower camel case, null members are written,
unknown source-configuration members are rejected, enum strings use the exact PascalCase names,
and `DateTimeOffset` values are ISO-8601 UTC. `YoloBox` retains `x`, `y`, `width`, `height`,
`classId`, `className`, and `confidence`.

```csharp
[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record YoloVideoSourceConfigurationFile(
    YoloVideoSourceConfiguration[] Sources);

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record YoloVideoSourceConfiguration(
    string Id,
    string Model,
    string Uri,
    double? TargetFps = null,
    int MaximumFrameAgeMilliseconds = 750,
    int OpenTimeoutMilliseconds = 10_000,
    int ReadTimeoutMilliseconds = 5_000,
    int InitialReconnectDelayMilliseconds = 250,
    int MaximumReconnectDelayMilliseconds = 5_000,
    int MaximumReconnectAttempts = 8,
    bool ApplyJitter = true);

[JsonConverter(typeof(JsonStringEnumConverter<YoloVideoJobState>))]
public enum YoloVideoJobState
{
    Queued,
    Starting,
    Running,
    Reconnecting,
    Stopping,
    StopDeadlineExceeded,
    Stopped,
    LimitExceeded,
    Cancelled,
    Failed
}

public sealed record YoloVideoWebError(
    string Code,
    bool Retryable);

public sealed record YoloVideoWebStatistics(
    long FramesRead,
    long FramesSelected,
    long FramesProcessed,
    long FramesDroppedByRate,
    long FramesDroppedByQueue,
    long FramesDroppedByAge,
    long FramesDroppedByReconnect,
    long DecodeFailures,
    long ReconnectAttempts,
    long Reconnects,
    int CurrentOwnedFrames,
    long CurrentOwnedBytes,
    int PeakOwnedFrames,
    long PeakOwnedBytes);

public sealed record YoloVideoStreamStartRequest(string SourceId);

public sealed record YoloVideoStreamJob(
    string JobId,
    string SourceId,
    string Model,
    YoloVideoJobState State,
    long ConnectionEpoch,
    int ReconnectAttempt,
    YoloVideoWebStatistics Statistics,
    DateTimeOffset QueuedAt,
    DateTimeOffset? TerminalAt,
    YoloVideoWebError? Error);

public sealed record YoloVideoStreamListResponse(YoloVideoStreamJob[] Jobs);

public sealed record YoloVideoSseFrameData(
    long SequenceNumber,
    long Epoch,
    double? PresentationSeconds,
    YoloBox[] Boxes);

public sealed record YoloVideoSseStateData(
    YoloVideoJobState State,
    long Epoch,
    int Attempt,
    YoloVideoReconnectReason? Reason,
    int? RetryDelayMilliseconds);

public sealed record YoloVideoSseCompleteData(
    YoloVideoJobState State,
    YoloVideoWebStatistics Statistics);

public sealed record YoloVideoSseErrorData(
    YoloVideoJobState State,
    YoloVideoWebError Error);

public sealed record YoloVideoNdjsonFrame(
    string Kind,
    long SequenceNumber,
    long Epoch,
    double? PresentationSeconds,
    YoloBox[] Boxes);

public sealed record YoloVideoNdjsonComplete(
    string Kind,
    YoloVideoWebStatistics Statistics);

public sealed record YoloVideoNdjsonError(
    string Kind,
    YoloVideoWebError Error);
```

The NDJSON `Kind` is exactly lowercase `frame`, `complete`, or `error`; it is not an enum. SSE
uses the same lowercase `frame`, `state`, `complete`, or `error` as the SSE `event:` field. SSE
event IDs are the `id:` header and are not members of the serialized data DTOs.

The source configuration's JSON members are `sources`, then `id`, `model`, `uri`, `targetFps`,
`maximumFrameAgeMilliseconds`, `openTimeoutMilliseconds`, `readTimeoutMilliseconds`,
`initialReconnectDelayMilliseconds`, `maximumReconnectDelayMilliseconds`,
`maximumReconnectAttempts`, and `applyJitter`. Job members are `jobId`, `sourceId`, `model`,
`state`, `connectionEpoch`, `reconnectAttempt`, `statistics`, `queuedAt`, `terminalAt`, and
`error`; list/start members are `jobs` and `sourceId`; error members are `code` and `retryable`.

SSE frame members are `sequenceNumber`, `epoch`, `presentationSeconds`, and `boxes`; state
members are `state`, `epoch`, `attempt`, `reason`, and `retryDelayMilliseconds`; complete members
are `state` and `statistics`; error members are `state` and `error`. NDJSON members are the same
payload members plus lowercase `kind` as specified above.

SSE event IDs start at `1` and never reset on reconnect. Each job retains a 256-event replay ring
with original wire bytes. `Last-Event-ID` accepts only unsigned decimal ASCII that fits a signed
64-bit value and is at least zero; malformed input is `400`. A future, stale, or invalid-gap
cursor is `410`; subscriber capacity is `429`.

Admission under the ring/coordinator gate performs validation, replay-window check,
process-then-job subscriber reservation, registration, and captures `cutoff=LatestEventId`.
Writer order is replay/snapshot, then queued IDs greater than cutoff, then live. A final gate
handoff eliminates duplicates or missed publishes during drain. A deterministic publish-during-
replay test is mandatory.

Missing `Last-Event-ID` sends an unnumbered current-state snapshot; it never consumes an event
ID. Keepalive comments occur every `15 s` without consuming IDs. Slow subscribers whose cursor
falls behind the ring are closed and resume as `410`, never allowed to backpressure detection.

All `Queued`/`Starting`, frame, source-state, and terminal events share one coordinator EventId
sequence. Teardown adds exactly one `complete` or one `error`; a terminal state is never also
emitted as a separate state event. New terminal-job subscribers either replay original IDs to
the terminal event and close, or receive one unnumbered exact terminal snapshot and close.

Terminal records remain for `15 min`, with a global cap of `1,000`, evicting oldest terminal
record first. Terminal insertion and eviction occur under the coordinator gate. Eviction first
closes every SSE subscriber still attached to that record, releases both per-job and process
subscriber counts, and only then removes the record. A partially completed replay/live HTTP
write is closed; exact bytes before the close are not replayable through an evicted ID. Subsequent
DELETE, GET, or SSE lookup for the evicted ID is `404`; retained terminal records hold no model,
active-job, worker, session, or model-capacity lease.

## Examples and convenience package

`Maomi.LLM.Runtime.Vision.Yolo.Media` is the small leaf convenience package. It includes the two
high-level APIs above and directly references the FFmpeg backend and encoded-image adapter, so a
single direct media package supplies both convenience paths. A user does not need a P/Invoke
package or source/session wiring.

`examples/Maomi.LLM.Yolo.Video.QuickStart` includes five runnable examples:

1. encoded image file through the `Maomi.LLM.Image`-backed image adapter;
2. local MP4 and Matroska H.264/H.265 through `DetectVideoFileAsync`;
3. RTSP/TCP through `DetectRtspAsync`;
4. Web upload to `/v1/vision/video/detect` with line-by-line NDJSON parsing;
5. configured Web live stream through `/admin/vision/streams` and SSE.

The sample directly references only `Yolo.Media` for image/video functionality. It never imports
native functions, manually opens libav, constructs a queue, or owns the FFmpeg source/session.
The Web examples use explicit base URL/model/source credentials supplied by the operator; no
arbitrary server URL is embedded in repository code.

## Maintainer-only vendor input gate

The `tools/video/ingest-ffmpeg-vendor.ps1` and Linux verifier flows are maintainer operations. They
accept explicit local archives, reject URL/network input, and read their separate Windows or Linux
lock. They never run during restore, build, package consumption, Web startup, or runtime source
opening. No repository task builds FFmpeg.

The lock uses legal/package schema and profile version 2 and contains only exact values:

- schema/profile version, expected source/vendor identity, and expected ZIP byte length/SHA-256;
- FFmpeg `7.1.1`, shared-library majors, packed libav API integers, and configure/capability
  fingerprint;
- required and forbidden exports for each library;
- exact payload relative path, x64 PE/ELF identity, byte length, and SHA-256 for every admitted
  native and legal evidence file;
- the recursive platform dependency graph, including admitted non-system dependencies;
- exact partial-struct sizes/offsets and call convention used by `LibraryImport`;
- LGPL 3.0-or-later, GPL 3.0-or-later, copyright, three-year source-offer, full source
  revision, build configuration, vendor archive, dependency/toolchain evidence, and
  relink/replacement information;
- a package manifest hash binding the values to runtime `FFMPEG-VENDOR-MANIFEST.json`.

The exact case-sensitive legal payload paths are `notices/FFMPEG-COPYRIGHT.txt`,
`notices/FFMPEG-SOURCE-OFFER.md`, `notices/FFMPEG-LINUX-SOURCE-OFFER.md`,
`notices/LGPL-3.0-or-later.txt`, and `notices/GPL-3.0-or-later.txt`. The separate source offers
identify the Windows and Linux corresponding-source boundaries; aliases or differently cased
entries are rejected.

`ingest-ffmpeg-vendor.ps1` validates the local ZIP, verifies x64 PE, closed dependency graph,
required exports, decoder/configuration capability, LGPLv3/GPLv3 profile evidence, and absence of
`.exe`, static libraries, installers, scripts, drivers, wildcard entries, network dependencies,
or unlisted files. The Windows ingest copies only lock-admitted DLL/legal files into the package
payload and emits `FfmpegAbiConstants.g.cs`; the Linux verifier applies the same exact-set checks
to the prebuilt SO payload without compiling FFmpeg. The GPLv3 notice is a separately sourced legal
artifact, while the LGPLv3 notice remains byte-identical to the vendor archive license. The tools
never contact the network.

`verify-ffmpeg-vendor.ps1` repeats the checks against the committed repository payload. Vendor
tests mutate each negative condition independently: ZIP hash, PE machine, one missing/extra
dependency, missing export, wrong capability, license/source-offer evidence, executable, static
library, wildcard, unlisted file, and network URL. No CMake, Ninja, compiler, configure, source
checkout, or rebuild step exists.

The package contains five separate dynamically linked FFmpeg libraries and one exact manifest for
each of `win-x64` and `linux-x64`, plus the five-file legal payload. A consumer may replace a
complete RID-specific shared-library set with compatible ABI-equivalent binaries under the
documented relink boundary. Each source-offer file is valid for at least three years after the
applicable non-source distribution and points to the exact revision and vendor release. The
application has no legal/media download step at runtime.

## Acceptance fixtures and package evidence

The repository commits deterministic, prevalidated fixtures; tests never download or regenerate
them at runtime and never invoke a system FFmpeg program.

| Fixture | Container/codec | Frames | Geometry | Timing |
| --- | --- | ---: | --- | --- |
| `h264-1080p.mp4` | MP4/H.264 | 60 | `1920×1080`, yuv420p, SAR 1:1 | 30 fps CFR, known B/order path |
| `h265-1080p.mkv` | Matroska/H.265 | 60 | `1920×1080`, yuv420p, SAR 1:1 | 30 fps CFR |
| `h264-rtsp-60.rtp.bin` | RTP-over-TCP/H.264 | 60 | from pinned H.264 stream | 30 fps exact packet/frame sequence |

H.264 and H.265 originate independently from the same immutable 60-frame `1920×1080` RGB24
source, not from H.264 decode re-encoding. The aggregate source is exactly `373,248,000` bytes;
both manifests carry the same aggregate and 60 per-frame source hashes.

Each manifest records source provenance, container/codec/profile/pixel format, 60-frame count,
PTS/time base, duration, geometry, stride, frame-byte count, frame/keyframe records, decoded RGB
length/SHA-256, and frozen boxes/class/count/tolerances/model hash. Frames `0,20,40,59` must
contain asymmetric interior nonempty boxes in both codecs. Every manifest has an external
`<manifest>.sha256` sidecar of 64 lowercase hex digits plus one LF and is hash-verified before
JSON parsing.

The RTSP manifest additionally records capture generator/executable/command/profile identity,
capture length/hash, RTP/TCP framing, SSRC/payload, packet ordinal/sequence/timestamp/marker/hash,
and 60 access-unit RTP timestamp/NAL/RGB hashes. The scripted server verifies the full sidecar,
manifest, packet, and frame graph before streaming.

Additional small fixtures cover rotation, SAR, missing PTS, VFR, truncation, stride, and 4K
downscale but cannot replace the two primary codec gates.

Encoded-image parity is a separate required gate. Selected source frames `0,20,40,59` are stored
as lossless PNG fixtures and decoded through `Maomi.LLM.Image` into RGB24. For both H.264 and
H.265, tests compare the decoded frame bytes and `YoloSession.Detect` boxes against the same frame
processed through `YoloVideoSession`. The encoded-image path uses the existing image convenience
adapter; a self-comparison that bypasses `Maomi.LLM.Image` does not satisfy this gate.

Package consumers receive an explicit model directory, model hash/length, exact package version
and single local source, isolated NuGet config/cache, exact fixture hashes, and a fresh
publish directory. Tests hash the nupkg, managed assemblies, manifests, native modules, and notices, reject
extra payload, preload only the package graph, and assert every loaded module is inside the
publish RID root. Each primary fixture runs exactly once through all 60 frames; every RGB hash
and box is compared. A sample-only or self-parity-only pass is insufficient.

## Benchmarks and qualification

### Phase instrumentation

The first benchmark instrument is internal and is not a public API. For every measured frame it
records:

1. demux plus H.264/H.265 decode;
2. swscale plus managed rotation;
3. `ImageView` construction plus fused YOLO letterbox/normalize;
4. YOLO graph inference;
5. postprocess plus NMS;
6. queue wait/age accounting.

Existing public `QueueDelay`, whole `DetectDuration`, and `ProcessingDuration` remain unchanged.
Internal phase timings never claim that a whole public Detect can be reconstructed from public
fields alone.

### Paired CPU direct/video benchmark

`paired-overhead` is a separate serial mode for H.264 and H.265, each with exactly 60 direct/video
pairs. The direct timer encloses whole `YoloSession.Detect` on independently owned bytes; the
video path uses `YoloVideoSession`. Pair order alternates by frame parity. Warmup opens a fresh
full fixture and never loops. Correctness compares both paths to frozen hash/box manifests
before direct/video parity.

Overhead is:

```text
100 * (sum(videoProcessingDuration) / sum(directDetectDuration) - 1)
```

Nearest-rank percentiles are:

```text
pX = sorted[ceil(X / 100 * count) - 1]
```

Each codec has its own pass gate `overheadPercent <= 20%`; 60 pairs cannot be pooled, trimmed,
looped, or borrowed across codecs.

### Video-only contention benchmark

An isolated mode runs fresh H.264 fixtures for 1/2/4 streams and exactly `60/120/240` timed video
frames. It creates no direct samples and records `directSampleCount=0`. Throughput is:

```text
totalProcessedFrames /
elapsedFromFirstStreamStartToLastStreamCompletion
```

It is aggregate contention evidence, never single-stream FPS. H.265 may repeat at one stream as
a codec comparison. Managed JIT and managed AOT runs are separate paired CPU reports; optional
ONNX Runtime evidence remains JIT-only. Frozen-fixture AOT evidence qualifies the 433-byte test
model and the video ownership/interoperation path. It is not evidence for real-model AOT latency.

### Functional, AOT, and soak qualification

Release qualification requires:

- H.264/H.265 file all-frame RGB hash and box correctness;
- RTSP scripted frame correctness and cancellation;
- one `win-x64` and one `linux-x64` Native AOT consumer;
- isolated package consumers for both RIDs with exact-loaded-module proof;
- Web upload and configured-live tests;
- paired managed CPU JIT and managed AOT reports with phase instrumentation;
- a required 10-minute short reconnect/ownership soak; and
- an optional 60-minute release-only soak.

The soak fails on owner/byte cap growth, stale post-reconnect Detect, retry of terminal error,
unclosed native handle, false release after a missed stop deadline, or retained memory/working
set above the accepted measured threshold. A 60-minute duration is never substituted as the
minimum gate; 10 minutes is the routine required soak, while 60 minutes is extra release evidence.

No tooling emits a `25–30 FPS` promise. AOT/JIT results use fresh processes and exact report,
model, fixture, package, source-lock, RID, SDK/ILC/CPU/GC, phase, count, ownership, and working-
set fields.

The accepted evidence and retained failures are catalogued by RID in
[`yolo-video-win-x64`](../benchmarks/yolo-video-win-x64/README.md) and
[`yolo-video-linux-x64`](../benchmarks/yolo-video-linux-x64/README.md). Complete evidence separates
frozen-fixture JIT/AOT qualification, real-model direct/video parity, package consumers, and
platform-specific loader evidence. A timed-out Windows real-model AOT process remains a failed
diagnostic and never implies completion, throughput, or real-time suitability. No Native AOT binary
may inherit a performance claim from reported AVX2/FMA alone; publication records the actual
instruction-set setting and report.

## Implementation-ready checklist

- [ ] Completed foundation commits remain intact; custom shim commit is removed by a new task.
- [ ] Video directly references `Maomi.LLM.Image`; `GetImageView` is borrowed RGB24 and no copy
      to `ImageBuffer` or Skia path occurs.
- [ ] Existing fused YOLO letterbox/normalize tensor path and public timing semantics remain.
- [ ] Contract, owner, one-shot, queue, sampler, reconnect, PTS, age, and teardown tests pass.
- [ ] Direct libav imports are source-generated, AOT-safe, narrow, and layout/version/export
      locked; no C shim or FFmpeg.AutoGen exists.
- [ ] Loader hashes and loads only the selected RID's exact `runtimes/<rid>/native` graph.
- [ ] Maintainer archive gates verify x64 PE/ELF, graph, exports/capabilities, license/source
      offer, and no executables/static libraries/network input.
- [ ] `Yolo.Media` convenience APIs forward events and clean up iterator, video session, and
      source; the caller-owned model remains valid until caller disposal.
- [ ] Encoded PNG bytes and video frames pass RGB24 and box parity through `Maomi.LLM.Image`.
- [ ] Image, MP4/MKV, RTSP/TCP, Web upload, and configured-live examples build and run.
- [ ] H.264/H.265 all-frame hashes/boxes and RTSP packet/frame manifests pass.
- [ ] Web admission, NDJSON, SSE replay, stop intent, deadline, host shutdown, and bounds pass.
- [ ] Both RID package consumers, both AOT consumers, paired JIT/AOT CPU benchmarks, required
      10-minute soak, and optional 60-minute release soak are evidenced within their stated scope.

## Release blockers

1. The custom shim remains, is rebuilt, or any task introduces CMake/Ninja/compiler/source FFmpeg
   build work.
2. The package lacks either exact prebuilt RID graph or the corresponding legal payload.
3. The loader can fall back to `PATH`, a system FFmpeg, another RID, or an unhashed module.
4. Direct libav ABI, offset, version, export, capability, or Native AOT tests fail.
5. Exact owner-frame accounting or fused borrowed-image preprocessing is bypassed.
6. Queue/reconnect/PTS/age/state transitions differ from the frozen managed session contract.
7. `StopDeadlineExceeded` falsely reports release or hosted shutdown releases the model while a
   worker remains active.
8. Fixture provenance, manifest pre-parse hash, all-frame RGB/box correctness, or package module
   evidence is incomplete.
9. Qualification lacks Web upload/live tests, package/AOT consumers, paired CPU JIT/AOT phase
   timing, or the required 10-minute soak.

## Implementation order

1. Remove the committed custom ABI scaffold and obsolete untracked source-build pipeline.
2. Add `GetImageView`, direct `Maomi.LLM.Image` dependency, and borrowed fused preprocessing.
3. Verify the maintainer-provided, hash-locked Windows and Linux FFmpeg 7.1.1 payloads.
4. Pin and test the direct libav ABI, SafeHandles, both loaders, and AOT callback.
5. Add deterministic file H.264/H.265 decoding, fixtures, and convenience file API.
6. Add RTSP/TCP reconnect/cancellation and convenience RTSP API.
7. Pack exact dual-RID assets, prove package/AOT consumers on both RIDs, and add quick-start examples.
8. Add Web upload/NDJSON, then configured stream/SSE/stop semantics.
9. Instrument phases, run paired CPU JIT/AOT and required 10-minute soak, and record evidence.
