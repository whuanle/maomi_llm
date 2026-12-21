# YOLO Video Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `win-x64` local-file and RTSP/TCP video detection through direct, hash-locked FFmpeg 7.1.1 shared libraries, plus `Yolo.Media`, package consumers, Web upload/live APIs, JIT/AOT evidence, and leak/reconnect qualification without changing retained video foundation commits.

**Architecture:** Keep the completed managed contracts, ownership, queue, sampler, and session pipeline; feed borrowed RGB24 `ImageView` values into the existing fused YOLO preprocess. Bind only the required libav 7.1.1 exports with source-generated `LibraryImport`, put file/RTSP convenience in the leaf `Maomi.LLM.Runtime.Vision.Yolo.Media` package, and make Web own bounded upload/live lifecycles while the runtime remains reusable and model-borrowing.

**Tech Stack:** C# / .NET 8–11, direct libav 7.1.1 `LibraryImport`, Native AOT, `Maomi.LLM.Image`, the existing pure-C# YOLO CPU engine, ASP.NET Core NDJSON/SSE, PowerShell verification scripts, hash-frozen fixtures, and standalone console test programs.

---

## Guardrails and external inputs

- Preserve commits `37cbef4`, `a858875`, and `7c7e195`. Remove the `7eac504` scaffold only through a new forward deletion task. Never reset, revert, amend, or recreate history.
- Do not add a C shim, CMake, Ninja, compiler task, FFmpeg source checkout, `FFmpeg.AutoGen`, FFmpeg CLI, `PATH` fallback, system DLL lookup, alternate RID, or network download.
- The maintainer supplies an approved local FFmpeg 7.1.1 shared-LGPLv3 ZIP path. The ingest task verifies it; it never manufactures lock hashes, ABI offsets, legal evidence, or source-offer material.
- The maintainer supplies the immutable 60-frame MP4, Matroska, RTP/TCP capture, lossless parity PNGs, source manifests, `.sha256` sidecars, and matching YOLO model directory. Tests hash all inputs before JSON parsing or inference and never regenerate them.
- Keep every future commit scoped to the files listed in that task. Run `git status --short` before each commit and do not stage unrelated work already present in the repository.

## File map

### Retained foundations and direct native adapter

- `src/Maomi.LLM.Runtime.Vision.Video/`: existing contracts/session pipeline; add direct `Maomi.LLM.Image` reference and borrowed-view preprocessing.
- `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/`: replace the tracked shim with `FfmpegVideoSource`, option/error contracts, narrow interop files, exact SafeHandles, AOT callback, loader, native RID payload, manifest, and legal notices.
- `src/Maomi.LLM.Runtime.Vision.Yolo.Media/`: new leaf package containing `YoloMediaModelExtensions.cs` and `README.md` only as public convenience surface.
- `tools/video/`: hash lock, local ingest/verifier, package test, benchmark runner, soak runner, and full qualification orchestrator.

### Tests, consumers, examples, and evidence

- `tests/Maomi.LLM.Video.Tests/`: managed, direct-libav, file/RTSP, parity, convenience, fixture, and cleanup tests using explicit command modes.
- `tests/Maomi.LLM.Yolo.Video.PackageConsumer/`: isolated package-only consumer with no project references.
- `tests/Maomi.LLM.Yolo.Video.AotConsumer/`: isolated package-only `win-x64` Native AOT consumer.
- `tests/Maomi.LLM.Web.Video.Tests/`: Web DTO, upload, live coordinator, SSE, DELETE, shutdown, and retention console tests.
- `examples/Maomi.LLM.Yolo.Video.QuickStart/`: five runnable encoded-image, local-file, RTSP, Web-upload, and Web-SSE examples.
- `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/`: internal phase observer, paired direct/video benchmark, contention mode, soak mode, and JSON report writing.
- `docs/benchmarks/yolo-video-win-x64/`: qualification summary and committed JIT/AOT/soak report metadata.

### Web integration

- `src/Maomi.LLM.Web/YoloVideoWebContracts.cs`: exact frozen wire DTOs and state enum.
- `src/Maomi.LLM.Web/YoloVideoUploadService.cs`: upload admission, temp-file ownership, NDJSON lifecycle, and cleanup.
- `src/Maomi.LLM.Web/YoloVideoUploadEndpoints.cs`: `POST /v1/vision/video/detect` route only.
- `src/Maomi.LLM.Web/YoloVideoSourceConfigurationLoader.cs`: strict server-owned source configuration loader.
- `src/Maomi.LLM.Web/YoloVideoLiveCoordinator.cs`: leases, job state, first-trigger latch, limits, terminal ledger, and shutdown.
- `src/Maomi.LLM.Web/YoloVideoSseWriter.cs`: replay ring, cutoff handoff, snapshots, events, keepalives, and subscriber closure.
- `src/Maomi.LLM.Web/YoloVideoLiveEndpoints.cs`: configured stream admin/SSE routes.
- Existing `src/Maomi.LLM.Web/Program.cs`, `WebJson.cs`, `YoloModelService.cs`, and `Maomi.LLM.Web.csproj` are modified only to register or expose the frozen video paths.

### Exact shim removal boundary

- Delete the ten tracked `7eac504` additions: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegNativeMethods.cs`, `Interop/FfmpegNativeTypes.cs`, `Interop/FfmpegSafeHandle.cs`, `native/CMakeLists.txt`, `native/include/maomi_ffmpeg.h`, `native/src/maomi_ffmpeg.c`, `native/tests/CMakeLists.txt`, `native/tests/maomi_ffmpeg_layout_probe.c`, `tests/Maomi.LLM.Video.Tests/FfmpegAbiTests.cs`, and `tools/video/test-ffmpeg-abi.ps1`.
- Modify `tests/Maomi.LLM.Video.Tests/Program.cs` only to remove the obsolete `--abi` dispatch.
- Remove only `.task5-probe/linux-image-benchmark.tar.gz`, `.task5-probe/linux-image-src.tar.gz`, `.task5-probe/xprobe`, `artifacts/ffmpeg-abi`, `artifacts/ffmpeg-abi-dev`, both projects' `bin` and `obj` directories, after path-containment checks. Leave every unrelated path untouched.

## Task 1: Remove the custom FFmpeg shim

**Files:**
- Delete: the ten tracked files listed in the exact shim removal boundary.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs`.
- Delete untracked/ignored: the nine obsolete artifact targets listed in the exact shim removal boundary.

- [x] **Step 1: Add a forbidden-artifact red check**

Run from the repository root:

```powershell
rg -n 'mff_|Mff[A-Z]|maomi_ffmpeg|FfmpegAbiTests|test-ffmpeg-abi|"--abi"' `
  src tests tools -g '!**/bin/**' -g '!**/obj/**'
```

Expected before removal: matches include the custom-shim types, native header/functions, ABI test, script, and `--abi` dispatch. This is the deliberate red baseline; no production code is changed.

- [x] **Step 2: Verify the historical boundary**

```powershell
git show --format= --name-status 7eac504
git status --short --untracked-files=all
```

Expected: the commit lists exactly the ten added files and the one modified test `Program.cs`; the status output is reviewed so no unrelated file can be included in this commit.

- [x] **Step 3: Remove the scaffold and obsolete artifacts**

Delete the tracked files with Git-aware removal:

```powershell
git rm `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegNativeMethods.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegNativeTypes.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegSafeHandle.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native/CMakeLists.txt `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native/include/maomi_ffmpeg.h `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native/src/maomi_ffmpeg.c `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native/tests/CMakeLists.txt `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native/tests/maomi_ffmpeg_layout_probe.c `
  tests/Maomi.LLM.Video.Tests/FfmpegAbiTests.cs `
  tools/video/test-ffmpeg-abi.ps1
```

Replace `tests/Maomi.LLM.Video.Tests/Program.cs` dispatch with exactly:

```csharp
if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--managed-session"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--managed-session");
    Environment.ExitCode = 2;
    return;
}

if (args is ["--contracts"])
{
    VideoContractTests.Run();
}
else if (args is ["--ownership-geometry"])
{
    VideoOwnershipTests.Run();
    VideoGeometryTests.Run();
}
else
{
    using var fixture = new ManagedVideoFixture();
    await VideoQueueTests.RunAsync(fixture);
    await YoloVideoSessionTests.RunAsync(fixture);
}
```

For each ignored target, resolve it under the repository and assert the final absolute path starts with the repository root plus a directory separator before calling `Remove-Item -LiteralPath`. Remove exactly the target list, including `xprobe` as a file or directory according to its resolved kind; do not use a broad wildcard.

- [x] **Step 4: Run the retained suites and forbidden scan**

```powershell
rg -n 'mff_|Mff[A-Z]|maomi_ffmpeg|FfmpegAbiTests|test-ffmpeg-abi|"--abi"' `
  src tests tools -g '!**/bin/**' -g '!**/obj/**'
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --contracts
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --ownership-geometry
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --managed-session
```

Expected: the `rg` command returns no matches; each retained suite prints its existing `PASS YOLO video ...` line and exits `0`.

- [x] **Step 5: Commit the forward removal**

```powershell
git add tests/Maomi.LLM.Video.Tests/Program.cs
git status --short
git commit -m "chore(video): remove custom FFmpeg shim"
```

Expected: the commit contains only the ten deletions and the single `Program.cs` dispatch edit. No tracked ignored-artifact deletion is added merely because it was absent from history.

## Task 2: Add borrowed `ImageView` preprocessing

**Files:**
- Modify: `src/Maomi.LLM.Runtime.Vision.Video/Maomi.LLM.Runtime.Vision.Video.csproj`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video/VideoFrame.cs`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video/YoloVideoSession.cs`.
- Create: `tests/Maomi.LLM.Video.Tests/VideoImageViewTests.cs`.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs`.

- [x] **Step 1: Write the failing borrowed-view and fused-path test**

Add `--image-view` dispatch and implement the test around an owned `YoloVideoFrame`:

```csharp
ImageView view = frame.GetImageView();
Check(view.Format == ImagePixelFormat.Rgb24);
Check(view.Width == geometry.DecodedWidth);
Check(view.Height == geometry.DecodedHeight);
Check(view.StrideBytes == geometry.StrideBytes);
Check(view.Pixels.SequenceEqual(frame.Pixels.Span));
unsafe
{
    ref byte frameByte = ref MemoryMarshal.GetReference(frame.Pixels.Span);
    ref byte viewByte = ref MemoryMarshal.GetReference(view.Pixels);
    Check(Unsafe.AreSame(ref frameByte, ref viewByte));
}
frame.Dispose();
Expect<ObjectDisposedException>(() => frame.GetImageView());
Console.WriteLine("PASS YOLO video ImageView borrowing.");
```

Add a test observer that fails if video processing calls `ImageBuffer`, `ImageDecoder`, `ImageConverter`, `ImageProcessor`, `ImageTensorBuffer`, or any Skia path. The pass criterion is one synchronous `YoloImage` constructed from the borrowed `ImageView` before the whole `YoloSession.Detect` call.

- [x] **Step 2: Run the new mode and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --image-view
```

Expected: compilation fails because `YoloVideoFrame.GetImageView()` does not exist or `Maomi.LLM.Image` is not referenced.

- [x] **Step 3: Add the direct dependency and zero-copy bridge**

Add the project reference without a Skia or Stb reference:

```xml
<ProjectReference Include="../Maomi.LLM.Image/Maomi.LLM.Image.csproj" />
```

Implement `GetImageView()` from the current exclusive owner:

```csharp
public ImageView GetImageView()
{
    IMemoryOwner<byte> owner = Volatile.Read(ref _owner)
        ?? throw new ObjectDisposedException(nameof(YoloVideoFrame));
    YoloVideoGeometry geometry = Info.Geometry;
    return new ImageView(
        owner.Memory.Span,
        geometry.DecodedWidth,
        geometry.DecodedHeight,
        geometry.StrideBytes,
        ImagePixelFormat.Rgb24);
}
```

Change the synchronous detection helper to:

```csharp
ImageView view = frame.GetImageView();
var image = new YoloImage(view.Pixels, view.Width, view.Height, view.StrideBytes);
YoloBox[] boxes = _detectionSession.Detect(
    in image,
    run.Options.Detection,
    run.CancellationToken);
```

Remove the old `ToYoloImage` allocation/copy path. Keep frame disposal in the helper `finally`, before the iterator can yield metadata and boxes.

- [x] **Step 4: Verify borrowed preprocessing and retained lifecycle behavior**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --image-view
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --managed-session
```

Expected: `PASS YOLO video ImageView borrowing.` and the existing managed-session suite both pass; no `ImageBuffer` or copy appears in the video hot path.

- [x] **Step 5: Commit the bridge**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Video/Maomi.LLM.Runtime.Vision.Video.csproj `
  src/Maomi.LLM.Runtime.Vision.Video/VideoFrame.cs `
  src/Maomi.LLM.Runtime.Vision.Video/YoloVideoSession.cs `
  tests/Maomi.LLM.Video.Tests/VideoImageViewTests.cs `
  tests/Maomi.LLM.Video.Tests/Program.cs
git commit -m "feat(video): add borrowed image view"
```

## Task 3: Ingest and verify the locked FFmpeg payload

**Files:**
- Create: `tools/video/ffmpeg-vendor.lock.json`.
- Create: `tools/video/ingest-ffmpeg-vendor.ps1`.
- Create: `tools/video/verify-ffmpeg-vendor.ps1`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegAbiConstants.g.cs`.
- Create: the exact DLL and dependency graph under `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json`.
- Create/retain: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/notices/FFMPEG-COPYRIGHT.txt`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/notices/FFMPEG-SOURCE-OFFER.md`.
- Rename: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/notices/LGPL-2.1-or-later.txt` to `LGPL-3.0-or-later.txt` without changing its bytes.
- Create from the approved upstream file: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/notices/GPL-3.0-or-later.txt`.

- [x] **Step 1: Write the verifier so absence fails**

The verifier accepts no URL or network value and has the same two entry modes in release and maintainer use:

```powershell
param([switch]$SelfTest)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$lockPath = Join-Path $PSScriptRoot 'ffmpeg-vendor.lock.json'
$payloadRoot = Join-Path $repositoryRoot `
  'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native'

$lock = Get-Content -LiteralPath $lockPath -Raw | ConvertFrom-Json -AsHashtable
Assert-ExactSchema -Value $lock
Assert-ExactZipIdentity -Value $lock
Assert-ExactPeGraph -Root $payloadRoot -Value $lock
Assert-ExactExportsAndCapabilities -Root $payloadRoot -Value $lock
Assert-ExactAbiLayout -Value $lock
Assert-ExactLegalEvidence -Value $lock
Assert-ExactManifestHash -Root $payloadRoot -Value $lock
if ($SelfTest) { Invoke-VendorNegativeMatrix -Lock $lock -Root $payloadRoot }
Write-Host $($SelfTest ? 'PASS FFmpeg vendor negative matrix.' : 'PASS FFmpeg vendor payload.')
```

The version 2 lock schema and `maomi-ffmpeg-win-x64-lgpl-v2` profile have explicit fields for ZIP length/hash, source/vendor identity, FFmpeg `7.1.1`, the full 40-character revision, ABI majors and packed versions, required and forbidden exports, configure/capability fingerprint, x64 PE metadata, every dependency edge, every admitted relative path/length/hash, exact partial-struct sizes/offsets/call convention, legal evidence, three-year offer URL, and manifest hash. No wildcard member is valid.

- [x] **Step 2: Run against the missing or unadmitted state and confirm failure**

```powershell
pwsh -NoProfile -File tools/video/verify-ffmpeg-vendor.ps1
```

Expected: a nonzero exit naming the missing lock or payload. The verifier must fail closed rather than skip because the external archive has not been ingested.

- [x] **Step 3: Implement local ingest and populate the exact payload**

Implement the ingest parameter as a local-only filesystem path:

```powershell
param(
    [Parameter(Mandatory = $true)]
    [string] $ZipPath
)

if ([Uri]::TryCreate($ZipPath, [UriKind]::Absolute, [ref]$uri) -and
    $uri.Scheme -notin @('file'))
{
    throw 'Vendor ZIP input must be a local file path.'
}
$resolvedZip = (Resolve-Path -LiteralPath $ZipPath).Path
Assert-UnderLocalFilesystem -Path $resolvedZip
Assert-ZipAgainstLock -ZipPath $resolvedZip -LockPath $PSScriptRoot
Assert-ClosedDependencyGraph -ZipPath $resolvedZip
Assert-NoExecutablesOrUnlistedEntries -ZipPath $resolvedZip
Copy-AdmittedPayload -ZipPath $resolvedZip
Write-AbiConstants -LockPath $PSScriptRoot
Write-VendorManifest -LockPath $PSScriptRoot
Write-Host 'PASS FFmpeg vendor ingest.'
```

The version 2 lock and manifest use only these case-sensitive legal paths: `notices/FFMPEG-COPYRIGHT.txt`, `notices/FFMPEG-SOURCE-OFFER.md`, `notices/LGPL-3.0-or-later.txt`, and `notices/GPL-3.0-or-later.txt`. Admitted runtime files are `avformat-61.dll`, `avcodec-61.dll`, `avutil-59.dll`, `swscale-8.dll`, and `swresample-5.dll`. `FFMPEG-SOURCE-OFFER.md` contains a no-placeholder written offer valid for at least three years after each applicable non-source distribution, the BtbN vendor release/download, official FFmpeg commit/snapshot, package/configuration SHA-256 values, full revision, exact configure command, and the caveat that embedded configuration alone does not prove dependency/toolchain revisions. `FfmpegAbiConstants.g.cs` is generated from exact lock values and is never regenerated by consumer restore/build.

- [x] **Step 4: Run positive and negative vendor qualification**

```powershell
pwsh -NoProfile -File tools/video/ingest-ffmpeg-vendor.ps1 `
  -ZipPath $approvedLocalZipPath
pwsh -NoProfile -File tools/video/verify-ffmpeg-vendor.ps1
pwsh -NoProfile -File tools/video/verify-ffmpeg-vendor.ps1 -SelfTest
```

Expected: `PASS FFmpeg vendor ingest.`, `PASS FFmpeg vendor payload.`, and `PASS FFmpeg vendor negative matrix.`. The negative matrix independently mutates ZIP hash, PE machine, missing/extra dependency, missing export, capability fingerprint, each legal file, executable/static-library entry, wildcard, unlisted file, and URL input.

- [x] **Step 5: Commit only the reviewed payload and gate**

```powershell
git add tools/video/ffmpeg-vendor.lock.json `
  tools/video/ingest-ffmpeg-vendor.ps1 `
  tools/video/verify-ffmpeg-vendor.ps1 `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegAbiConstants.g.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/notices
git commit -m "build(video): ingest locked FFmpeg vendor payload"
```

## Task 4: Add direct libav interop, loader, and AOT callback

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvFormatNative.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvCodecNative.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvUtilNative.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/SwScaleNative.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvFormatTypes.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvCodecTypes.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvFrameTypes.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/AvSafeHandles.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegInterruptCallback.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegNativeLibrary.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoOptions.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspOptions.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegErrors.cs`.
- Create: `tests/Maomi.LLM.Video.Tests/FfmpegOptionTests.cs`, `FfmpegAbiContractTests.cs`, `FfmpegNativeLibraryTests.cs`, and `FfmpegInterruptCallbackTests.cs`.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs` and the test project.

- [x] **Step 1: Write failing option/ABI/loader/callback tests**

Add `--ffmpeg-abi` dispatch. Tests reject every invalid option range before native initialization, reject all `DllImportAttribute` and AutoGen-shaped imports, compare `Marshal.SizeOf<T>()` and `Marshal.OffsetOf<T>()` with every generated lock constant, and assert all failure paths use redacted `AbiMismatch/false`.

The loader test replaces or mutates a copied package root one condition at a time and asserts each fail-closed result:

```csharp
ExpectFfmpeg("AbiMismatch", retryable: false, () =>
    FfmpegNativeLibrary.Initialize(copiedRoot, "win-x64"));
Check(FfmpegNativeLibrary.LoadedPaths.All(path =>
    IsContainedBy(path, copiedRidRoot) && HashMatchesManifest(path)),
    "Only exact absolute package modules load.");
```

The callback test verifies the function reads one atomically published unmanaged flag, allocates zero managed bytes, and returns `0/1` without throwing or entering user code.

- [x] **Step 2: Run `--ffmpeg-abi` and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --ffmpeg-abi
```

Expected: compile errors for the new option types, direct import classes, generated layout types, loader, or interrupt callback.

- [x] **Step 3: Implement narrow direct bindings and exact resolution**

Declare each required export individually. A representative import is:

```csharp
internal static partial class AvFormatNative
{
    [LibraryImport("avformat-61", EntryPoint = "avformat_open_input")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static unsafe partial int OpenInput(
        out AvFormatContextHandle context,
        byte* path,
        nint inputFormat,
        nint options);
}
```

Create exact partial layouts only for the fields used by the frozen demux/decode/RGB/RTSP path. Every `unsafe`/fixed layout maps to a generated `FfmpegAbiConstants` entry; any version, required-export, field, or capability mismatch throws `AbiMismatch/false` before source use.

Implement the AOT callback without a managed callback or native cancel DLL:

```csharp
internal static unsafe class FfmpegInterruptCallback
{
    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    internal static int Interrupt(void* opaque) =>
        Volatile.Read(ref Unsafe.AsRef<int>(opaque)) == 0 ? 0 : 1;
}
```

`FfmpegNativeLibrary` verifies `win-x64`, manifest, RID root, every length/hash, the recursive non-system PE graph, and the version/export/capability probes; it preloads topologically, installs the assembly import resolver before the first `LibraryImport`, and returns absolute preloaded handles only. It never returns `null`, searches `PATH`, consults a system directory, or tries another RID.

SafeHandles own format, codec, packet, frame, scaler, dictionary, and interrupt resources. Each release routine is single-owner, non-throwing at finalization, and all normal teardown closes handles in reverse creation order.

- [x] **Step 4: Verify managed and Native AOT contracts**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --ffmpeg-abi
dotnet publish tests/Maomi.LLM.Video.Tests -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-aot-abi
& artifacts/video-aot-abi/Maomi.LLM.Video.Tests.exe --ffmpeg-abi
```

Expected: `PASS FFmpeg ABI and loader contract.` in managed and AOT executions; publish has no AOT warning and all loaded modules resolve below the publish `runtimes/win-x64/native` root.

- [x] **Step 5: Commit direct libav interop**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoOptions.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspOptions.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegErrors.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegOptionTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegAbiContractTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegNativeLibraryTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegInterruptCallbackTests.cs `
  tests/Maomi.LLM.Video.Tests/Program.cs `
  tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj
git commit -m "feat(video): add direct libav interop"
```

## Task 5: Decode local files and prove encoded-image parity

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegFrameConverter.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegGeometry.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegPts.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegExactMemoryOwner.cs`.
- Create: `tools/video/fixture-source-profile.json`.
- Add: `tests/Maomi.LLM.Video.Tests/fixtures/video/h264-1080p.mp4` and its `h264-1080p.manifest.json` plus `h264-1080p.manifest.json.sha256`.
- Add: `tests/Maomi.LLM.Video.Tests/fixtures/video/h265-1080p.mkv` and its `h265-1080p.manifest.json` plus `h265-1080p.manifest.json.sha256`.
- Add: `tests/Maomi.LLM.Video.Tests/fixtures/video/parity/{h264,h265}-frame-{0000,0020,0040,0059}.png`.
- Add small rotation, SAR, missing-PTS, VFR, truncation, stride, and 4K-downscale fixtures with their own manifests and sidecars.
- Create: `tests/Maomi.LLM.Video.Tests/FfmpegFixtureManifestTests.cs`, `FfmpegFileDecodeTests.cs`, `FfmpegImageParityTests.cs`, and `FfmpegFailureMappingTests.cs`.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs` and `Maomi.LLM.Video.Tests.csproj`.

- [x] **Step 1: Write the fixture, file-decode, RGB, and box parity tests**

Add `--ffmpeg-file <model-directory>` dispatch. Before JSON parsing, each manifest test reads exactly 64 lowercase hexadecimal digits followed by one LF from the sidecar and verifies it against `SHA256.HashData(File.ReadAllBytes(manifestPath))`.

The file test uses the manifest rather than assumptions:

```csharp
foreach (VideoFixture fixture in manifest.Fixtures)
{
    await VerifyInputsAsync(fixture);
    await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
        fixture.MediaPath, fixture.DecoderOptions, cancellationToken);
    YoloVideoReadResult connected = await source.ReadAsync(cancellationToken);
    CheckTransition(connected, YoloVideoReadKind.Connected, epoch: 0, attempt: 0);

    for (long frameNumber = 0; frameNumber < 60; frameNumber++)
    {
        YoloVideoReadResult read = await source.ReadAsync(cancellationToken);
        using YoloVideoFrame frame = read.Frame!;
        Check(frame.Info.SequenceNumber == frameNumber + 1);
        Check(frame.Info.Geometry.PixelExtentBytes == frame.Length);
        Check(frame.Length == fixture.Frames[frameNumber].RgbLength);
        CheckHex(SHA256.HashData(frame.Pixels.Span), fixture.Frames[frameNumber].RgbSha256);
    }

    Check((await source.ReadAsync(cancellationToken)).Kind == YoloVideoReadKind.EndOfStream);
}
Console.WriteLine("PASS FFmpeg H.264/H.265 file fixtures.");
```

For frame indices `0,20,40,59`, decode each lossless PNG through `Maomi.LLM.Image` and the existing encoded-image adapter. Process the corresponding video frame through the same `YoloSession`. Assert visible RGB byte equality and exact ordered box equality within the frozen per-box numeric tolerances; assert that the PNG path was actually decoded through `ImageDecoder`, not regenerated from the video result.

Negative cases reject a second concurrent `ReadAsync`, malformed/truncated input, unsupported format, structural timestamp failure, inconsistent geometry, impossible owner size, and cancellation. They assert exact redacted `FfmpegVideoException` fields and retryability.

- [x] **Step 2: Run the new file mode and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- `
  --ffmpeg-file $modelDirectory
```

Expected: compile failure for `FfmpegVideoSource`, frame conversion, manifest helper, or parity runner. The test must not download, generate, or invoke `ffmpeg`/`ffprobe` to avoid the missing fixture.

- [x] **Step 3: Implement deterministic H.264/H.265 file decoding**

Implement the public one-source surface:

```csharp
public sealed class FfmpegVideoSource : IYoloVideoSource
{
    public static ValueTask<FfmpegVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions? options = null,
        CancellationToken cancellationToken = default);

    public YoloVideoSourceInfo Info { get; }
    public ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default);
    public ValueTask DisposeAsync();
}
```

One instance owns one native file session. `ReadAsync` rejects overlap, emits `Connected(0,0)` once, sends and receives packets until a decoded frame or demux EOF is reached, treats normal `EAGAIN`/`EOF` as state control, and produces frames in display order. `FfmpegPts` uses the frozen 64-bit offline unwrap; `FfmpegGeometry` applies SAR, rotation, no-crop bounded scaling, and upright display coordinates exactly once.

`FfmpegExactMemoryOwner` exposes `Memory.Length == pixelLength == PixelExtentBytes` while returning any larger hidden array to its pool only when the frame is disposed. The `FfmpegFrameConverter` writes RGB24 directly into the exact visible owner and never returns a libav buffer after handoff. Source cleanup uses one shared task and never reports complete before the active native call and handles return.

- [x] **Step 4: Verify all frames, RGB hashes, boxes, and image parity**

```powershell
pwsh -NoProfile -File tools/video/verify-ffmpeg-vendor.ps1
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- `
  --ffmpeg-file $modelDirectory
dotnet publish tests/Maomi.LLM.Video.Tests -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-aot-file
& artifacts/video-aot-file/Maomi.LLM.Video.Tests.exe --ffmpeg-file $modelDirectory
```

Expected: `PASS FFmpeg H.264/H.265 file fixtures.`, `PASS FFmpeg RGB and box parity.`, and `PASS Maomi.LLM.Image/video RGB and box parity.` in managed and AOT runs. Every codec processes exactly 60 frames, and every manifest/sidecar/model/fixture hash is checked.

- [x] **Step 5: Commit file decode and parity**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegFrameConverter.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegGeometry.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegPts.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegExactMemoryOwner.cs `
  tools/video/fixture-source-profile.json `
  tests/Maomi.LLM.Video.Tests/fixtures/video `
  tests/Maomi.LLM.Video.Tests/FfmpegFixtureManifestTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegFileDecodeTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegImageParityTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegFailureMappingTests.cs `
  tests/Maomi.LLM.Video.Tests/Program.cs `
  tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj
git commit -m "feat(video): decode MP4 and Matroska frames"
```

## Task 6: Add RTSP/TCP reconnect and hard-cancellation boundaries

**Files:**
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegErrors.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspReconnectPolicy.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspClock.cs`.
- Add: `tests/Maomi.LLM.Video.Tests/fixtures/video/h264-rtsp-60.rtp.bin` and its manifest plus `.sha256` sidecar.
- Create: `tests/Maomi.LLM.Video.Tests/ScriptedRtspServer.cs`, `FfmpegRtspTests.cs`, `FfmpegRtspFailureTests.cs`, and `FfmpegCancellationTests.cs`.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs`.

- [x] **Step 1: Write reconnect, scripted-packet, and teardown tests**

Add `--ffmpeg-rtsp <model-directory>` dispatch. The scripted server verifies the capture manifest, packet ordinal, TCP framing, SSRC, sequence, timestamp, marker, access-unit, RGB, and model-box hashes before it streams anything.

The first test matrix asserts:

```text
Connected(epoch=0, attempt=0)
Reconnecting(old epoch, attempt=N, reason, delay)
Reconnected(new epoch, attempt=N)
Frame(new epoch)
```

Sequence numbers survive reconnect; the 32-bit RTP unwrap resets at the first PTS of each epoch; delay is `min(initial * 2^(N-1), maximum)` and deterministic jitter covers the inclusive whole-millisecond range `[floor(delay/2), delay]`.

The retry test forces `NetworkIo`, `ReadTimeout`, `OpenTimeout`, and clean EOF and asserts a retry. It forces authentication, unsupported, malformed, limit, decode, and caller cancellation and asserts no retry. Exhaustion is `ReconnectAttemptsExceeded/false` with the last native status.

The cancellation test enters a controllable blocked native read, calls `DisposeAsync` concurrently from two callers, sets the interrupt flag, and asserts the cleanup task remains incomplete, source/session/model capacity remains held, and no handle is freed until the native call returns.

- [x] **Step 2: Run the RTSP mode and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- `
  --ffmpeg-rtsp $modelDirectory
```

Expected: compile or runtime failure for `ConnectRtspAsync`, reconnect policy, scripted server, or cooperative cancellation tests.

- [x] **Step 3: Implement RTSP/TCP reconnect and cleanup**

Add the public factory while keeping the file and RTSP options distinct:

```csharp
public static ValueTask<FfmpegVideoSource> ConnectRtspAsync(
    Uri uri,
    FfmpegRtspOptions? options = null,
    CancellationToken cancellationToken = default);
```

Before native work, validate literal `rtsp://`, reject redirects/protocol switch, and force `rtsp_transport=tcp`. Direct package callers may provide hostnames; the Web layer separately permits configured literal IPv4 or bracketed IPv6 only.

Reconnect transition publication and context ownership are ordered as one state machine:

1. emit `Reconnecting` using the old epoch and selected attempt/reason/delay;
2. wait the policy delay;
3. fully dispose the failed attempt;
4. open and probe a fresh context;
5. increment the connection epoch and emit `Reconnected` with the same attempt;
6. accept a new epoch frame and reset the consecutive-failure streak only then.

Codec or geometry change is `UnsupportedFormatChange/false` and no retry. Cancellation sets the `AVIOInterruptCB` atomic state and never preempts native work with thread abort, `DllImport`-style callback marshalling, or early resource release.

- [x] **Step 4: Verify RTSP correctness, retry policy, and hard boundary**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --ffmpeg-rtsp $modelDirectory
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --ffmpeg-file $modelDirectory
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- --managed-session
dotnet publish tests/Maomi.LLM.Video.Tests -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-aot-rtsp
& artifacts/video-aot-rtsp/Maomi.LLM.Video.Tests.exe --ffmpeg-rtsp $modelDirectory
```

Expected: `PASS FFmpeg RTSP reconnect and cancellation.`, all 60 scripted frames/RGB hashes/boxes pass, file and managed suites remain green, and AOT retains the same observable transitions and cleanup order.

- [x] **Step 5: Commit RTSP/TCP support**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegErrors.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspReconnectPolicy.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegRtspClock.cs `
  tests/Maomi.LLM.Video.Tests/fixtures/video `
  tests/Maomi.LLM.Video.Tests/ScriptedRtspServer.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegRtspTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegRtspFailureTests.cs `
  tests/Maomi.LLM.Video.Tests/FfmpegCancellationTests.cs `
  tests/Maomi.LLM.Video.Tests/Program.cs
git commit -m "feat(video): add RTSP reconnect source"
```

## Task 7: Add the leaf `Yolo.Media` convenience package

**Files:**
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo.Media/Maomi.LLM.Runtime.Vision.Yolo.Media.csproj`.
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo.Media/YoloMediaModelExtensions.cs`.
- Create: `src/Maomi.LLM.Runtime.Vision.Yolo.Media/README.md`.
- Create: `tests/Maomi.LLM.Video.Tests/YoloMediaConvenienceTests.cs`.
- Modify: `tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj`.
- Modify: `tests/Maomi.LLM.Video.Tests/Program.cs`.
- Modify: `Maomi.LLM.slnx`.

- [x] **Step 1: Write failing package API and ownership tests**

Add `--media-convenience <model-directory>` dispatch. Reflection checks the exact signatures and confirms each result element is `YoloVideoEvent`, not `YoloVideoFrameResult`:

```csharp
public static IAsyncEnumerable<YoloVideoEvent> DetectVideoFileAsync(
    this YoloModel model, string path,
    FfmpegVideoOptions? ffmpegOptions = null,
    YoloVideoOptions? videoOptions = null,
    CancellationToken cancellationToken = default);

public static IAsyncEnumerable<YoloVideoEvent> DetectRtspAsync(
    this YoloModel model, Uri uri,
    FfmpegRtspOptions? ffmpegOptions = null,
    YoloVideoOptions? videoOptions = null,
    CancellationToken cancellationToken = default);
```

Use an internal observer/factory boundary to assert that file convenience copies options to `Offline`, RTSP copies options to `Live`, caller records are never mutated, and every frame/transition event is forwarded. Exhaust EOF, normal fault, cancellation, consumer `break`, and iterator disposal; record the sequence `iterator -> video session -> source`. After enumeration, the test disposes the caller-owned model and observes `model` last, so the complete observed order is `iterator -> video session -> source -> model`.

Add a project-graph assertion that `Video`, `Video.FFmpeg`, `Vision.Yolo`, `Vision.StbImageSharp`, and `Image` have no reference to `Vision.Yolo.Media`. `Yolo.Media` is the only media convenience layer that directly references both `Video.FFmpeg` and `Vision.StbImageSharp`.

- [x] **Step 2: Run convenience tests and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- `
  --media-convenience $modelDirectory
```

Expected: compile failure for the missing leaf project, extension type, or exact `YoloVideoEvent` signatures.

- [x] **Step 3: Create the leaf package and one-source iterators**

The project directly references only the two convenience dependencies needed from this leaf:

```xml
<ProjectReference Include="../Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj" />
<ProjectReference Include="../Maomi.LLM.Runtime.Vision.StbImageSharp/Maomi.LLM.Runtime.Vision.StbImageSharp.csproj" />
```

`YoloMediaModelExtensions` lives in `Maomi.LLM.Runtime.Models.Vision.Yolo` and uses a private async iterator core. Opening is deferred until first `MoveNextAsync`. Each call creates one source and one one-shot `YoloVideoSession`; there is no static or shared session, no model ownership, and no extension in the FFmpeg backend.

Implement finalization in one path:

```csharp
IAsyncEnumerator<YoloVideoEvent>? iterator = null;
YoloVideoSession? session = null;
FfmpegVideoSource? source = null;
try
{
    source = await sourceFactory(cancellationToken);
    session = model.CreateVideoSession();
    iterator = session.ProcessAsync(source, normalizedOptions, cancellationToken)
        .GetAsyncEnumerator(cancellationToken);
    while (await iterator.MoveNextAsync())
        yield return iterator.Current;
}
finally
{
    if (iterator is not null) await iterator.DisposeAsync();
    if (session is not null) await session.DisposeAsync();
    if (source is not null) await source.DisposeAsync();
}
```

Partially acquired resources skip only the acquisitions that did not happen. Cleanup runs on EOF, fault, cancellation, `break`, and iterator disposal. The helper never disposes the borrowed model. Encoded-image convenience remains transitively available from `Maomi.LLM.Runtime.Vision.StbImageSharp`.

- [x] **Step 4: Verify API, events, and teardown order**

```powershell
dotnet run --project tests/Maomi.LLM.Video.Tests -c Release -- `
  --media-convenience $modelDirectory
dotnet build Maomi.LLM.slnx -c Release
```

Expected: `PASS Yolo.Media convenience and teardown.`, the extension forwards the exact event sequence, and the observed final cleanup order is `iterator -> video session -> source -> model`.

- [x] **Step 5: Commit the leaf package**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Yolo.Media `
  tests/Maomi.LLM.Video.Tests/YoloMediaConvenienceTests.cs `
  tests/Maomi.LLM.Video.Tests/Program.cs `
  tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj `
  Maomi.LLM.slnx
git commit -m "feat(video): add Yolo.Media convenience package"
```

## Task 8: Package the native graph and add consumers plus five examples

**Files:**
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj`.
- Create: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets`.
- Create: `tests/Maomi.LLM.Yolo.Video.PackageConsumer/Maomi.LLM.Yolo.Video.PackageConsumer.csproj`, `Program.cs`, and `NuGet.Config`.
- Create: `tests/Maomi.LLM.Yolo.Video.AotConsumer/Maomi.LLM.Yolo.Video.AotConsumer.csproj`, `Program.cs`, and `NuGet.Config`.
- Create: `tools/video/test-yolo-video-package.ps1`.
- Create: `examples/Maomi.LLM.Yolo.Video.QuickStart/Maomi.LLM.Yolo.Video.QuickStart.csproj` and `Program.cs`.
- Create: `examples/Maomi.LLM.Yolo.Video.QuickStart/ImageExample.cs`, `FileExample.cs`, `RtspExample.cs`, `WebUploadExample.cs`, and `WebLiveExample.cs`.
- Create: `examples/Maomi.LLM.Yolo.Video.QuickStart/README.md`.
- Modify: `tools/pack-runtime-modules.ps1` and `Maomi.LLM.slnx`.

- [x] **Step 1: Write isolated package and sample acceptance checks**

Both consumers reference only `Maomi.LLM.Runtime.Vision.Yolo.Media` as a package and receive the exact package version, single local source, isolated cache, model directory/hash/length, fixture hashes, and fresh publish directory. A consumer program opens the encoded image, runs both 60-frame codecs, and prints one final line only after all boxes and hashes match:

```csharp
using var imageSession = model.CreateSession();
IReadOnlyList<YoloBox> imageBoxes = imageSession.Detect(imagePath);

await foreach (YoloVideoEvent @event in model.DetectVideoFileAsync(videoPath))
    if (@event.Kind == YoloVideoEventKind.Frame)
        VerifyFrozenFrame(@event.Frame!, manifest);

Console.WriteLine("PASS isolated Yolo.Media package consumer.");
```

The package script enumerates the nupkg, managed dependency assemblies, manifest, five DLLs, and exact four legal notices; it hashes every admitted file, rejects every extra native/legal payload entry, preloads only the admitted graph, and asserts all loaded PE modules are under the publish RID root and hash-match the package manifest.

- [x] **Step 2: Run the package script before transitive assets are complete**

```powershell
pwsh -NoProfile -File tools/video/test-yolo-video-package.ps1 `
  -PackageVersion $packageVersion `
  -ModelDirectory $modelDirectory
```

Expected: fail because the native manifest/DLL graph is not yet copied by a package target or the consumer has a project/direct-reference leak.

- [x] **Step 3: Pack the exact graph and create five examples**

The FFmpeg project packs all five admitted DLLs and `FFMPEG-VENDOR-MANIFEST.json` as native RID assets. It packs the exact four legal notices under `notices/` and packs the explicit transitive target. The target contains one explicit `Include` per admitted runtime and legal path; a wildcard is rejected. From `buildTransitive`, the package root is one parent directory, not two:

```xml
<Project>
  <ItemGroup Condition="'$(RuntimeIdentifier)' == 'win-x64'">
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\avformat-61.dll"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/avformat-61.dll" />
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\avcodec-61.dll"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/avcodec-61.dll" />
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\avutil-59.dll"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/avutil-59.dll" />
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\swscale-8.dll"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/swscale-8.dll" />
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\swresample-5.dll"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/swresample-5.dll" />
    <None Include="$(MSBuildThisFileDirectory)..\runtimes\win-x64\native\FFMPEG-VENDOR-MANIFEST.json"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json" />
  </ItemGroup>
  <ItemGroup>
    <None Include="$(MSBuildThisFileDirectory)..\notices\FFMPEG-COPYRIGHT.txt"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="THIRD-PARTY-NOTICES/FFMPEG-COPYRIGHT.txt" />
    <None Include="$(MSBuildThisFileDirectory)..\notices\FFMPEG-SOURCE-OFFER.md"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="THIRD-PARTY-NOTICES/FFMPEG-SOURCE-OFFER.md" />
    <None Include="$(MSBuildThisFileDirectory)..\notices\LGPL-3.0-or-later.txt"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="THIRD-PARTY-NOTICES/LGPL-3.0-or-later.txt" />
    <None Include="$(MSBuildThisFileDirectory)..\notices\GPL-3.0-or-later.txt"
          CopyToOutputDirectory="PreserveNewest"
          CopyToPublishDirectory="PreserveNewest"
          Link="THIRD-PARTY-NOTICES/GPL-3.0-or-later.txt" />
  </ItemGroup>
</Project>
```

Reject any package restore that causes a second RID, a system DLL, or an unhashed module. `Yolo.Media` contains no native binaries; it acquires the exact backend transitively.

The quick-start project has one direct package/project reference to `Yolo.Media` for image/video functionality. `Program.cs` dispatches these five modes:

```text
image        -> ImageExample
file         -> FileExample
rtsp         -> RtspExample
web-upload   -> WebUploadExample
web-live     -> WebLiveExample
```

The examples never import libav, open a queue/source/session manually, or embed arbitrary server URLs. Web modes require operator-supplied base URL/model/source/API/admin credentials and parse NDJSON/SSE line by line.

- [x] **Step 4: Verify package consumers, Native AOT, and all examples**

```powershell
pwsh -NoProfile -File tools/pack-runtime-modules.ps1
pwsh -NoProfile -File tools/video/test-yolo-video-package.ps1 `
  -PackageVersion $packageVersion -ModelDirectory $modelDirectory
dotnet publish tests/Maomi.LLM.Yolo.Video.AotConsumer `
  -c Release -r win-x64 -p:PublishAot=true `
  -o artifacts/video-package-aot
& artifacts/video-package-aot/Maomi.LLM.Yolo.Video.AotConsumer.exe `
  --model $modelDirectory --fixture-root tests/Maomi.LLM.Video.Tests/fixtures/video
dotnet build examples/Maomi.LLM.Yolo.Video.QuickStart -c Release
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- image --model $modelDirectory --image $imagePath
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- file --model $modelDirectory --video $videoPath
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- rtsp --model $modelDirectory --uri $rtspUri
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- web-upload --base-url $webBaseUrl --api-key $apiKey --model $modelId --video $videoPath
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- web-live --base-url $webBaseUrl --api-key $apiKey --admin-key $adminKey --source $sourceId
```

Expected: package and AOT consumers print `PASS isolated Yolo.Media package consumer.`; the package script prints `PASS exact Yolo.Media package graph.`; the five example modes compile. RTSP and Web examples additionally run when their explicit local server credentials are supplied.

- [x] **Step 5: Commit package assets and consumers**

```powershell
git add src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/buildTransitive `
  tests/Maomi.LLM.Yolo.Video.PackageConsumer `
  tests/Maomi.LLM.Yolo.Video.AotConsumer `
  tools/video/test-yolo-video-package.ps1 `
  examples/Maomi.LLM.Yolo.Video.QuickStart `
  tools/pack-runtime-modules.ps1 `
  Maomi.LLM.slnx
git commit -m "test(video): qualify package consumers and examples"
```

## Task 9: Add frozen Web DTOs and offline upload NDJSON

**Files:**
- Create: `src/Maomi.LLM.Web/YoloVideoWebContracts.cs`.
- Create: `src/Maomi.LLM.Web/YoloVideoUploadService.cs`.
- Create: `src/Maomi.LLM.Web/YoloVideoUploadEndpoints.cs`.
- Modify: `src/Maomi.LLM.Web/Program.cs`.
- Modify: `src/Maomi.LLM.Web/WebJson.cs`.
- Modify: `src/Maomi.LLM.Web/YoloModelService.cs`.
- Modify: `src/Maomi.LLM.Web/Maomi.LLM.Web.csproj`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/Maomi.LLM.Web.Video.Tests.csproj`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/Program.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/WebVideoTestHost.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoWebJsonContractTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoUploadTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoUploadFailureTests.cs`.
- Modify: `Maomi.LLM.slnx`.

- [x] **Step 1: Write exact wire-contract and HTTP red tests**

Serialize the frozen C# records with `WebJson` and assert exact lower-camel member names, null emission, enum spelling, and the literal NDJSON `Kind` strings. The job record is non-negotiably:

```csharp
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
```

Its members are `jobId`, `sourceId`, `model`, `state`, `connectionEpoch`, `reconnectAttempt`, `statistics`, `queuedAt`, `terminalAt`, and `error`. `YoloVideoSseFrameData` instead keeps `SequenceNumber`, `Epoch`, nullable `PresentationSeconds`, and `Boxes`; `YoloVideoSseStateData` keeps `State`, `Epoch`, `Attempt`, nullable `Reason`, and nullable `RetryDelayMilliseconds`. Those SSE property names serialize as `sequenceNumber`, `epoch`, `presentationSeconds`, `boxes`, `state`, `attempt`, `reason`, and `retryDelayMilliseconds`.

The upload test starts an in-process authenticated `WebApplication`, sends a 60-frame MP4 or MKV body, and asserts `application/x-ndjson`, 60 lowercase `frame` lines, then exactly one lowercase `complete` line. On a failure after headers it expects one `error` line and no `complete`; on cancellation/connection loss it expects cleanup with no synthetic terminal JSON. Admission tests assert no body byte is read before authentication and route/query/content/model validation.

The same suite force-tests upload slot, global upload capacity, disk reservation, per-model shared gate, known/chunked body, 64 KiB progress, no-progress `15 s`, full-copy `10 min`, `413`, `408`, `429`, `507`, temp path containment, delete rollback, and reverse-order lease release.

- [x] **Step 2: Run Web tests and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --upload $modelDirectory
```

Expected: compile errors for missing Web video DTOs, upload service/endpoints, test host, or model lease API.

- [x] **Step 3: Add exact contracts, model lease, and upload lifecycle**

Create all frozen public Web records in `YoloVideoWebContracts.cs`:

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
    Queued, Starting, Running, Reconnecting, Stopping,
    StopDeadlineExceeded, Stopped, LimitExceeded, Cancelled, Failed
}

public sealed record YoloVideoWebError(string Code, bool Retryable);
public sealed record YoloVideoWebStatistics(
    long FramesRead, long FramesSelected, long FramesProcessed,
    long FramesDroppedByRate, long FramesDroppedByQueue, long FramesDroppedByAge,
    long FramesDroppedByReconnect, long DecodeFailures, long ReconnectAttempts,
    long Reconnects, int CurrentOwnedFrames, long CurrentOwnedBytes,
    int PeakOwnedFrames, long PeakOwnedBytes);
public sealed record YoloVideoStreamStartRequest(string SourceId);
public sealed record YoloVideoStreamListResponse(YoloVideoStreamJob[] Jobs);

public sealed record YoloVideoSseFrameData(
    long SequenceNumber, long Epoch, double? PresentationSeconds, YoloBox[] Boxes);
public sealed record YoloVideoSseStateData(
    YoloVideoJobState State, long Epoch, int Attempt,
    YoloVideoReconnectReason? Reason, int? RetryDelayMilliseconds);
public sealed record YoloVideoSseCompleteData(
    YoloVideoJobState State, YoloVideoWebStatistics Statistics);
public sealed record YoloVideoSseErrorData(
    YoloVideoJobState State, YoloVideoWebError Error);

public sealed record YoloVideoNdjsonFrame(
    string Kind, long SequenceNumber, long Epoch,
    double? PresentationSeconds, YoloBox[] Boxes);
public sealed record YoloVideoNdjsonComplete(
    string Kind, YoloVideoWebStatistics Statistics);
public sealed record YoloVideoNdjsonError(
    string Kind, YoloVideoWebError Error);
```

Add the `WebJson` source-generation entries for every record/array and leave default Web lower-camel behavior with null writing enabled. `Kind` is a string and only receives `frame`, `complete`, or `error`.

In `YoloModelService`, add a shared per-model video/image lease returned only after the existing slot/model/lifetime checks. The upload endpoint acquires route/auth, query/content type/model/access, upload slot, global upload capacity, per-model lease, and disk reservation in that order, with rollback after every failure. It then sets a request-local `512 MiB` body limit, writes 64 KiB chunks into a host-owned random `CreateNew` file below the configured temp root, and resets a 15-second no-progress timer on each successful read.

After the complete body closes, convenience processing opens one `Offline/Block` helper. Only frame events become NDJSON frame records; EOF adds one complete record. A post-header failure adds one error record. Cleanup cancels and waits the iterator, disposes video session/source, validates containment, deletes the file, and releases disk/model/upload capacity in reverse order. The temp path never reaches the response or diagnostics.

Change `Maomi.LLM.Web.csproj` to reference `Yolo.Media` for image/video functionality; remove direct Web references to `Vision.StbImageSharp` and `Vision.Yolo`.

- [x] **Step 4: Verify exact JSON and upload admission/cleanup**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --contracts
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --upload $modelDirectory
dotnet publish src/Maomi.LLM.Web -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-web-offline-aot
```

Expected: `PASS Web video wire contracts.` and `PASS Web video upload and cleanup.`; Web Native AOT publish completes and the host starts with no missing `JsonSerializerContext` member or direct FFmpeg reference.

- [x] **Step 5: Commit Web upload support**

```powershell
git add src/Maomi.LLM.Web/YoloVideoWebContracts.cs `
  src/Maomi.LLM.Web/YoloVideoUploadService.cs `
  src/Maomi.LLM.Web/YoloVideoUploadEndpoints.cs `
  src/Maomi.LLM.Web/Program.cs `
  src/Maomi.LLM.Web/WebJson.cs `
  src/Maomi.LLM.Web/YoloModelService.cs `
  src/Maomi.LLM.Web/Maomi.LLM.Web.csproj `
  tests/Maomi.LLM.Web.Video.Tests/Maomi.LLM.Web.Video.Tests.csproj `
  tests/Maomi.LLM.Web.Video.Tests/Program.cs `
  tests/Maomi.LLM.Web.Video.Tests/WebVideoTestHost.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoWebJsonContractTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoUploadTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoUploadFailureTests.cs `
  Maomi.LLM.slnx
git commit -m "feat(web): add YOLO video upload NDJSON"
```

## Task 10: Add strict live-source configuration and job coordination

**Files:**
- Create: `src/Maomi.LLM.Web/YoloVideoSourceConfigurationLoader.cs`.
- Create: `src/Maomi.LLM.Web/YoloVideoLiveCoordinator.cs`.
- Create: `src/Maomi.LLM.Web/YoloVideoLiveEndpoints.cs`.
- Modify: `src/Maomi.LLM.Web/Program.cs`.
- Modify: `src/Maomi.LLM.Web/YoloModelService.cs`.
- Modify: `src/Maomi.LLM.Web/YoloVideoWebContracts.cs` if a non-wire internal coordination type is required.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoSourceConfigurationTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoLiveCoordinatorTests.cs`.
- Modify: `tests/Maomi.LLM.Web.Video.Tests/Program.cs`.

- [x] **Step 1: Write strict-config and admission tests**

Add `--live-coordinator <model-directory>` dispatch. The config fixture's exact JSON root is:

```json
{
  "sources": [
    {
      "id": "camera-1",
      "model": "yolo11n",
      "uri": "rtsp://127.0.0.1:8554/live",
      "targetFps": 5,
      "maximumFrameAgeMilliseconds": 750,
      "openTimeoutMilliseconds": 10000,
      "readTimeoutMilliseconds": 5000,
      "initialReconnectDelayMilliseconds": 250,
      "maximumReconnectDelayMilliseconds": 5000,
      "maximumReconnectAttempts": 8,
      "applyJitter": false
    }
  ]
}
```

Reject duplicate root members, unknown root members, unknown nested members, missing/duplicate IDs, missing models, non-literal-IP URIs, hostnames, zone-qualified IPv6, usernames/passwords/queries/fragments, non-`rtsp://`, redirect, invalid target FPS/age/timeouts/retry values, and a config outside a regular server-owned file. Assert the source URI never appears in list/job output or diagnostics.

Admission tests reserve one model lease and job capacity before `POST /admin/vision/streams` returns `202 Queued`; two active jobs are allowed and the third is `429`. There is no unreserved ghost job. A queued job moves through `Starting -> Running`, a reconnect event yields `Reconnecting -> Running`, and failure maps to terminal `Failed` only after teardown.

- [x] **Step 2: Run the live-coordinator mode and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --live-coordinator $modelDirectory
```

Expected: compile failure for the strict loader/coordinator/endpoints or missing model-lease path.

- [x] **Step 3: Implement strict config, state, leases, and limits**

`YoloVideoSourceConfigurationLoader` parses `MAOMI_YOLO_VIDEO_SOURCES` with the source-generated `WebJson` metadata and `[JsonUnmappedMemberHandling(Disallow)]` on both root and nested records. It additionally validates canonical literal-IP `rtsp://` values and duplicates. It runs at host startup, before any live route advertises readiness.

The coordinator serializes state/ledger changes with one critical section. It maintains:

```text
max active jobs: 2
queued model lease: acquired before 202
SSE subscribers: 8 per job / 16 process
frame limit: 108,000 processed frames
time limit: one hour from QueuedAt
terminal retention: 15 minutes / 1,000 records
```

The worker opens one `Live/DropOldest` convenience iterator, publishes queued/starting/running/reconnecting state from source transitions, and counts `FramesProcessed` only after a committed frame result. A limit acquires the same first-trigger latch but never publishes terminal `LimitExceeded` before actual worker/session/source teardown finishes.

Start/list endpoints are:

```text
POST /admin/vision/streams -> 202 queued job
GET  /admin/vision/streams -> state only, never source URI
GET  /v1/vision/streams/{jobId}/events -> reserved for SSE task
```

Register the live coordinator hosted service after model service construction, so host shutdown can stop video before model disposal.

- [x] **Step 4: Verify strict config, job capacity, and state transitions**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- --contracts
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --live-coordinator $modelDirectory
dotnet publish src/Maomi.LLM.Web -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-web-live-aot
```

Expected: `PASS strict YOLO video source configuration.` and `PASS live job admission/state.`, the third simultaneous job is `429`, and AOT startup rejects an invalid source file without a hostname resolution or FFmpeg process invocation.

- [x] **Step 5: Commit live configuration and coordinator foundation**

```powershell
git add src/Maomi.LLM.Web/YoloVideoSourceConfigurationLoader.cs `
  src/Maomi.LLM.Web/YoloVideoLiveCoordinator.cs `
  src/Maomi.LLM.Web/YoloVideoLiveEndpoints.cs `
  src/Maomi.LLM.Web/Program.cs `
  src/Maomi.LLM.Web/YoloModelService.cs `
  src/Maomi.LLM.Web/YoloVideoWebContracts.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoSourceConfigurationTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoLiveCoordinatorTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/Program.cs
git commit -m "feat(web): coordinate configured video jobs"
```

## Task 11: Complete SSE replay, stop intent, terminal retention, and shutdown

**Files:**
- Create: `src/Maomi.LLM.Web/YoloVideoSseWriter.cs`.
- Modify: `src/Maomi.LLM.Web/YoloVideoLiveCoordinator.cs`.
- Modify: `src/Maomi.LLM.Web/YoloVideoLiveEndpoints.cs`.
- Modify: `src/Maomi.LLM.Web/Program.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoSseReplayTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoDeleteTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoRetentionTests.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoShutdownTests.cs`.
- Modify: `tests/Maomi.LLM.Web.Video.Tests/Program.cs`.

- [x] **Step 1: Write race, stop, deadline, and retention red tests**

SSE tests publish during replay, including exactly at cutoff admission, and assert the final handoff replays original wire bytes, drains every queued `id > cutoff`, then switches to live with no duplicate or gap. `Last-Event-ID` accepts unsigned ASCII decimal `0..Int64.MaxValue`; malformed is `400`; future/stale/invalid-gap is `410`; subscriber capacity is `429`.

With no cursor, an active job receives one unnumbered current-state snapshot; a retained terminal job receives one unnumbered exact `complete` or `error` snapshot and closes. A cursor replay receives numbered original events through the terminal event and closes. Event IDs start at `1`, never reset on reconnect, and keepalives occur every 15 seconds without consuming IDs.

The DELETE race test uses one coordinator latch for the first `Stop`, `Limit`, or `Cancel`. Assert:

```text
teardown completes within 15 s -> 200 + exact terminal DTO
deadline expires                 -> 202 + StopDeadlineExceeded; leases remain
unknown/evicted                  -> 404
repeat retained terminal         -> 200 + unchanged terminal DTO
repeat StopDeadlineExceeded      -> 202 + unchanged state; leases remain
DELETE cannot replace Limit/Cancel with Stop
teardown failure                 -> Failed after actual cleanup attempt
```

Retention tests insert 1,001 terminal records, assert oldest eviction, close every attached SSE subscriber, release both capacity counters, return `404` later, and verify retained records hold no worker/model/session/active-job lease. A partial HTTP write at eviction is closed; exact pre-close bytes are not replayable through the evicted ID.

- [x] **Step 2: Run SSE/DELETE/retention tests and confirm the red state**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --sse-stop $modelDirectory
```

Expected: missing replay writer, coordinator terminal/stop methods, DELETE route behavior, or retention test support.

- [x] **Step 3: Implement SSE ring, stop coordination, retention, and shutdown**

`YoloVideoSseWriter` retains exactly 256 original SSE wire byte arrays per job and assigns one coordinator EventId sequence to `Queued`/`Starting`, frame, source-state, and terminal events. `SSE event IDs are not DTO properties`; they are `id:` headers. `event:` is exactly lowercase `frame`, `state`, `complete`, or `error`.

Admission executes under the coordinator gate: parse cursor, validate replay window, reserve process capacity then job capacity, register subscriber, and capture `cutoff=LatestEventId`. It replays/snapshots, queues live publications after cutoff, reacquires the gate for final handoff, drains all IDs above cutoff, and switches to live only after the queue is empty. Slow readers that fall behind close and resume as `410`; they never backpressure inference.

Implement DELETE so every request joins the existing cancellation/teardown task. It never creates a second worker. The first trigger latch records `Stop`, `Limit`, or `Cancel`; failure overrides it with `Failed`. `StopDeadlineExceeded` is nonterminal and retains every lease/counter. On eventual native return, the terminal result maps the unchanged first trigger to `Stopped`, `LimitExceeded`, or `Cancelled`.

Terminal insertion evicts oldest after the 15-minute/1,000-record rules. Eviction first closes all subscribers and releases both subscriber capacities, then removes the record. A retained terminal record contains no active model/session/worker/capacity lease.

Hosted service registration remains model then video. Shutdown closes video intake first, acquires `Cancel` for every active job, waits for actual cooperative teardown with no 30-second host cutoff, then permits `YoloModelService.StopAsync` to dispose models.

- [x] **Step 4: Verify replay races, DELETE, retention, and host shutdown**

```powershell
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- `
  --sse-stop $modelDirectory
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- --retention
dotnet run --project tests/Maomi.LLM.Web.Video.Tests -c Release -- --shutdown $modelDirectory
dotnet publish src/Maomi.LLM.Web -c Release -r win-x64 `
  -p:PublishAot=true -o artifacts/video-web-aot
```

Expected: `PASS SSE replay/cooperative stop.`, `PASS terminal retention and eviction.`, and `PASS video-first host shutdown.`. Repeated DELETE outcomes exactly match the frozen `200/202/404` matrix, and shutdown does not release a model while any live cooperative native call remains.

- [x] **Step 5: Commit SSE and terminal lifecycle behavior**

```powershell
git add src/Maomi.LLM.Web/YoloVideoSseWriter.cs `
  src/Maomi.LLM.Web/YoloVideoLiveCoordinator.cs `
  src/Maomi.LLM.Web/YoloVideoLiveEndpoints.cs `
  src/Maomi.LLM.Web/Program.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoSseReplayTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoDeleteTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoRetentionTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoShutdownTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/Program.cs
git commit -m "feat(web): add video SSE and cooperative stop"
```

## Task 12: Add phase instrumentation and paired JIT/AOT benchmarks

**Files:**
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Maomi.LLM.Yolo.Video.Benchmarks.csproj`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Program.cs`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoPairedBenchmark.cs`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoContentionBenchmark.cs`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoPhaseObserver.cs`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoBenchmarkReport.cs`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/README.md`.
- Create: `tools/video/run-yolo-video-benchmark.ps1`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video/Maomi.LLM.Runtime.Vision.Video.csproj`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video/YoloVideoSession.cs`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs`.
- Modify: `src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegFrameConverter.cs`.
- Modify: `Maomi.LLM.slnx`.

- [x] **Step 1: Write report, pair-order, and formula tests**

Add `--self-test` to the benchmark project. Freeze 60 direct/video pairs per codec, alternate direct-first/video-first by pair parity, and reject pooled/trimmed/looped counts. The correctness check verifies each path against the fixture frame hashes and boxes before timing parity. The overhead assertion is:

```csharp
double overheadPercent = 100 *
    (report.VideoProcessingTicks.Sum() /
     (double)report.DirectDetectTicks.Sum() - 1);
if (overheadPercent > 20)
    throw new InvalidOperationException(
        $"Codec {report.Codec} exceeded 20% video pipeline overhead.");
```

Nearest-rank percentile calculation is exactly:

```csharp
double Percentile(double[] values, double percentile)
{
    double[] sorted = values.Order().ToArray();
    int index = checked((int)Math.Ceiling(percentile / 100 * sorted.Length) - 1);
    return sorted[index];
}
```

The report fails if either codec has count other than 60, directSampleCount other than 60, any pair is reused, model/fixture/package/source-lock RID hashes are absent, JIT and AOT are mixed, or a managed public timing field has been repurposed to represent a phase not defined by the design.

- [x] **Step 2: Run the benchmark self-test and confirm the red state**

```powershell
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- --self-test
```

Expected: compile or test failure because the benchmark project, internal observer, or report schema does not exist.

- [x] **Step 3: Add internal phase timing and paired/contention runners**

Expose a benchmark-only internal observer through `InternalsVisibleTo`; do not add a public phase API and do not change the meaning of `QueueDelay`, `DetectDuration`, or `ProcessingDuration`. Each timed frame records:

1. demux plus H.264/H.265 decode;
2. swscale plus managed rotation;
3. borrowed `ImageView` construction plus fused letterbox/normalize;
4. graph inference;
5. postprocess plus NMS;
6. queue wait and age accounting.

The paired runner uses a fresh process per managed JIT/AOT run. Warmup opens a fresh fixture and consumes it without looping. Direct samples own independent exact RGB buffers and time only whole `YoloSession.Detect`; video samples use `YoloVideoSession` and the public `ProcessingDuration`. H.264 and H.265 have independent 60-pair gates.

The video-only contention mode opens fresh H.264 inputs for `1`, `2`, and `4` streams and times exactly `60`, `120`, and `240` aggregate processed frames. Throughput is:

```text
totalProcessedFrames /
elapsedFromFirstStreamStartToLastStreamCompletion
```

`directSampleCount` is `0` in contention reports. H.265 may repeat only as a separate one-stream codec comparison; it is not pooled with H.264. No run emits a `25–30 FPS` promise.

The report records runtime kind, source-lock hash, vendor-manifest hash, package version/hash, model length/hash, fixture lengths/hashes, RID, SDK/ILC versions, CPU, GC mode/configuration, codec, phase arrays, pair counts, ownership peaks, working-set baseline/peak/end, elapsed duration, overhead, percentiles, and pass/fail reason.

- [x] **Step 4: Run and verify separate paired JIT/AOT evidence**

```powershell
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- `
  --paired-overhead --model $modelDirectory --report artifacts/yolo-video/jit-paired.json
pwsh -NoProfile -File tools/video/run-yolo-video-benchmark.ps1 `
  -Runtime Aot -ModelDirectory $modelDirectory `
  -ReportPath artifacts/yolo-video/aot-paired.json
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- `
  --contention --model $modelDirectory --report artifacts/yolo-video/jit-contention.json
```

Expected: the self-test and all measured codecs pass at 60 pairs each; reports contain separate H.264/H.265 JIT and AOT fields, each overhead is `<= 20%`, and the contention report contains exact `60/120/240` frame counts. Any correctness mismatch or missing report field fails before publishing a speed result.

- [x] **Step 5: Commit benchmark infrastructure**

```powershell
git add benchmarks/Maomi.LLM.Yolo.Video.Benchmarks `
  tools/video/run-yolo-video-benchmark.ps1 `
  src/Maomi.LLM.Runtime.Vision.Video/Maomi.LLM.Runtime.Vision.Video.csproj `
  src/Maomi.LLM.Runtime.Vision.Video/YoloVideoSession.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegVideoSource.cs `
  src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/FfmpegFrameConverter.cs `
  Maomi.LLM.slnx
git commit -m "bench(video): add paired JIT and AOT evidence"
```

## Task 13: Run the required reconnect and ownership soaks

**Files:**
- Create: `tools/video/run-yolo-video-soak.ps1`.
- Create: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoSoakRunner.cs`.
- Modify: `benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Program.cs`.
- Create: `tests/Maomi.LLM.Web.Video.Tests/YoloVideoCoordinatorSoakTests.cs`.
- Modify: `tests/Maomi.LLM.Web.Video.Tests/Program.cs`.

- [x] **Step 1: Write duration and failure-sentinel tests**

The soak runner accepts a positive elapsed-seconds value for smoke runs; release qualification
requires exactly `600` seconds. The benchmark self-test injects one failure for every report
sentinel and rejects a `599`-second qualification report:

- current owner frames or bytes exceed the configured cap;
- an old-epoch frame reaches Detect after `Reconnecting`;
- a terminal authentication/format/decode/limit error is retried;
- a native handle remains open after teardown;
- a `StopDeadlineExceeded` job releases capacity or a later DELETE relabels its first intent;
- retained working set grows beyond the frozen measured threshold;
- native cleanup completes before the blocked call returns.

- [x] **Step 2: Run a dry failure-matrix check**

```powershell
pwsh -NoProfile -File tools/video/run-yolo-video-soak.ps1 `
  -DurationSeconds 2 -ModelDirectory $realModelDirectory `
  -ReportPath artifacts/yolo-video/soak-smoke.json
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- --self-test
```

Expected: the short smoke report passes, and the self-test confirms every injected schema and
lifecycle sentinel. The smoke report is not release qualification evidence.

- [x] **Step 3: Implement the required reconnect/ownership workload**

The benchmark mode runs for the full requested wall-clock duration in a fresh process with the
exact real YOLOv8n model. It repeatedly:

1. opens a fresh H.264 file source and one-shot `YoloVideoSession` for every reference/measured pass;
2. consumes the complete 60-frame fixture exactly once per pass;
3. compares every measured box result with the untrimmed reference pass;
4. records sequence/stale-frame, terminal-read/retry, native-handle, capacity, owner-frame/byte, and
   working-set evidence;
5. writes one final report only after every active source and session returns owned frames and
   native handles to zero.

RTSP reconnect and Web deadline behavior are covered by the retained functional/coordinator suites;
the timed soak intentionally isolates repeat fresh-file/session ownership. The runner never replays
an in-memory fixture or speeds up the clock. A 60-minute run is extra evidence only; it never
substitutes for the required 10-minute pass.

- [x] **Step 4: Run the required soak and optional release soak**

```powershell
pwsh -NoProfile -File tools/video/run-yolo-video-soak.ps1 `
  -DurationSeconds 600 -ModelDirectory $realModelDirectory `
  -ReportPath artifacts/yolo-video/soak-10m.json
pwsh -NoProfile -File tools/video/run-yolo-video-soak.ps1 `
  -DurationSeconds 3600 -ModelDirectory $realModelDirectory `
  -ReportPath artifacts/yolo-video/soak-60m.json
```

Expected: the first command runs at least ten real minutes and prints `PASS required 10-minute YOLO video soak.`. The second, when intentionally run for release evidence, prints `PASS optional 60-minute YOLO video soak.`. Either reports zero stale Detect, terminal retry, leaked handle, false deadline release, cap excess, or accepted retained-memory growth.

- [x] **Step 5: Commit soak infrastructure**

```powershell
git add tools/video/run-yolo-video-soak.ps1 `
  benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/YoloVideoSoakRunner.cs `
  benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Program.cs `
  tests/Maomi.LLM.Web.Video.Tests/YoloVideoCoordinatorSoakTests.cs `
  tests/Maomi.LLM.Web.Video.Tests/Program.cs
git commit -m "test(video): add reconnect ownership soak"
```

## Task 14: Qualify and document the `win-x64` release

**Files:**
- Create: `tools/video/qualify-yolo-video.ps1`.
- Create: `docs/benchmarks/yolo-video-win-x64/README.md`.
- Create: `docs/benchmarks/yolo-video-win-x64/jit-paired.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/aot-paired.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/real-yolov8n-jit-paired.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-timeout.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-first-frame.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-paired.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/jit-contention.json`.
- Create: `docs/benchmarks/yolo-video-win-x64/soak-10m.json`.
- Modify: `docs/models/yolo-video-support.md` to mark only actually completed evidence.
- Modify: `src/Maomi.LLM.Runtime.Vision.Yolo.Media/README.md` and the quick-start README only for accepted command/API facts.

- [x] **Step 1: Write one fail-closed qualification orchestrator**

The script takes an exact local package path/version, frozen fixture-model directory, real-model
directory, approved vendor ZIP path, and report destination. It fails if package/model identity is
not frozen, if JIT/AOT report metadata does not match source-lock/package/model/fixture hashes, if
either codec lacks exactly 60 ordered direct/video pairs, if formulas or ownership evidence do not
recalculate, if the required soak is absent, or if unrelated staged work appears in the file
allowlist. `-Preflight` never requires reports; `-ValidateReportsOnly` consumes retained evidence and
explicitly does not claim that the full command sequence ran again.

Its execution order is fixed:

1. forbidden-term and history guard;
2. vendor verify;
3. retained managed tests;
4. ImageView, direct ABI, file, parity, RTSP, and convenience tests;
5. isolated package and AOT consumer;
6. Web contract, upload, live, SSE, DELETE, retention, and shutdown tests;
7. Web Native AOT publish/start smoke;
8. paired JIT report;
9. paired AOT report;
10. required 10-minute soak;
11. Markdown links, whitespace, and status checks;
12. evidence schema and README consistency.

- [x] **Step 2: Run the orchestrator in strict preflight mode**

```powershell
pwsh -NoProfile -File tools/video/qualify-yolo-video.ps1 `
  -PackageVersion $packageVersion `
  -FrozenPackagePath $frozenPackagePath `
  -ModelDirectory $modelDirectory `
  -RealModelDirectory $realModelDirectory `
  -ApprovedVendorZip $approvedLocalZipPath `
  -Preflight
```

Expected: every external input and fixed file path is validated; a missing report, package, model, fixture, vendor archive, or unrelated staged file causes a nonzero result with no accepted qualification marker.

- [x] **Step 3: Run complete qualification and produce evidence**

```powershell
pwsh -NoProfile -File tools/video/verify-ffmpeg-vendor.ps1
pwsh -NoProfile -File tools/video/qualify-yolo-video.ps1 `
  -PackageVersion $packageVersion `
  -FrozenPackagePath $frozenPackagePath `
  -ModelDirectory $modelDirectory `
  -RealModelDirectory $realModelDirectory `
  -ApprovedVendorZip $approvedLocalZipPath
```

When retained Task 12/13 reports are consumed without rerunning the long soak, use:

```powershell
pwsh -NoProfile -File tools/video/qualify-yolo-video.ps1 `
  -PackageVersion $packageVersion `
  -FrozenPackagePath $frozenPackagePath `
  -ModelDirectory $modelDirectory `
  -RealModelDirectory $realModelDirectory `
  -ApprovedVendorZip $approvedLocalZipPath `
  -ValidateReportsOnly
```

`README.md` reports the exact machine, date, package version, source-lock/vendor-manifest/model/fixture hashes, managed JIT and managed AOT results, 60 pair counts per codec, phase summaries, package/module proof, Web AOT proof, and required 10-minute soak result. It does not promise a fixed FPS, does not count an optional 60-minute run as a substitute, and labels unsupported Linux/macOS/ARM/32-bit/HW decode boundaries.

The README must separate tiny-model paired AOT qualification, complete real-model JIT parity,
the bounded and complete real-model AOT evidence, and the retained failed real-model AOT timeout.
It discloses the `AVX2`/`FMA` host and the benchmark-only `-p:IlcInstructionSet=native` publication
setting without converting the retained failed run into a performance result.

- [x] **Step 4: Run read-only consistency and release checks**

```powershell
rg -n 'mff_|Mff[A-Z]|maomi_ffmpeg|FFmpeg\.AutoGen|CMakeLists|ffmpeg\.exe|ffprobe\.exe|DllImportAttribute' `
  src tests tools benchmarks examples -g '!**/bin/**' -g '!**/obj/**'
rg -n 'YoloVideoFrameResult.*DetectVideoFileAsync|DetectVideoFileAsync.*YoloVideoFrameResult|YoloVideoStreamJob\([^)]*Epoch|long Epoch,\s*int Attempt' `
  src tests examples benchmarks docs
git diff --check
git diff --cached --check
git status --short --untracked-files=all
```

Expected: no forbidden production binding/shim/CLI/system-path reference, no frame-only convenience signature, no generic Web job `Epoch/Attempt` field, no whitespace error, and only the intended qualification files when the final evidence commit is prepared.

- [x] **Step 5: Commit accepted qualification evidence**

```powershell
git add tools/video/qualify-yolo-video.ps1 `
  docs/benchmarks/yolo-video-win-x64/README.md `
  docs/benchmarks/yolo-video-win-x64/jit-paired.json `
  docs/benchmarks/yolo-video-win-x64/aot-paired.json `
  docs/benchmarks/yolo-video-win-x64/real-yolov8n-jit-paired.json `
  docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-timeout.json `
  docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-first-frame.json `
  docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-paired.json `
  docs/benchmarks/yolo-video-win-x64/jit-contention.json `
  docs/benchmarks/yolo-video-win-x64/soak-10m.json `
  docs/models/yolo-video-support.md `
  docs/superpowers/plans/2026-12-20-yolo-video-support.md `
  src/Maomi.LLM.Runtime.Vision.Yolo.Media/README.md `
  examples/Maomi.LLM.Yolo.Video.QuickStart/README.md
git commit -m "test(video): qualify win-x64 direct libav release"
```

## Plan self-review

- [x] Spec coverage: Tasks 1–6 implement every removal/runtime/vendor/file/RTSP/AOT/borrowed-image requirement; Tasks 5 and 7 add encoded-image/video RGB and box parity plus event-returning convenience; Tasks 7–8 add the leaf package, consumers, and five examples; Tasks 9–11 implement exact Web DTO/upload/SSE/stop/retention; Tasks 12–14 add paired JIT/AOT benchmark, required soak, and qualification.
- [x] Red-flag scan: every production field, public signature, legal filename, removal path, HTTP status, terminal state, duration, and output command is concrete. External ZIP/model/fixture values are supplied as explicit required script arguments and are hash-verified rather than invented.
- [x] Type consistency: convenience returns `YoloVideoEvent`; job DTOs use `ConnectionEpoch` and `ReconnectAttempt`; SSE state uses `Epoch` and `Attempt`; NDJSON uses nullable `PresentationSeconds`; the four legal filenames and `FFMPEG-VENDOR-MANIFEST.json` are identical across package, scripts, and consumer checks.
- [x] Safety consistency: only `LibraryImport` is accepted, no C/source-build path is reintroduced, no system/PATH fallback is added, and cleanup sequences retain leases until native work and actual teardown complete.
- [x] Repository consistency: every commit command names only its task files, every task has a red/green command and expected output, and the final qualification validates the retained mandatory 10-minute soak without replacing it with the optional 60-minute run or rerunning the workload.
