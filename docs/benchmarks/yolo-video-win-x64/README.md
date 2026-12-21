# YOLO video `win-x64` qualification

## Accepted boundary

The accepted evidence covers the direct-libav YOLO video path on `win-x64`: local H.264/H.265
decode, RGB conversion, borrowed-view preprocessing, ownership, managed JIT, managed AOT, the
isolated package/AOT consumer, and the Web Native AOT health path. The qualification record
consumes the retained Task 12/13 reports through `-ValidateReportsOnly`; the long benchmarks and
the 10-minute soak are not rerun by that gate.

This is a measured compatibility and lifecycle boundary, not a fixed frame-rate promise. It does
not qualify Linux, macOS, ARM, 32-bit Windows, GPU decoding, hardware decode, or a stable `25–30
FPS` service target.

The measured host was Windows 10.0.26300 with an Intel Core i5-13600KF (20 logical processors),
`X64`, `win-x64`, .NET 11.0.0, SDK 11.0.100, workstation GC, interactive/concurrent latency, and
Native AOT ILC 11.0.0. The evidence timestamps are on 2026-12-21 at UTC+08:00.

## Frozen inputs

| Input | Length | SHA-256 |
| --- | ---: | --- |
| `Maomi.LLM.Runtime.Vision.Video.FFmpeg.0.1.5.nupkg` | 37098482 | `4c4cf470193b93e27601fa79c930424e4b8cd94dd85c671c3595ece6a8b2191d` |
| approved FFmpeg ZIP | 55500099 | `A5B24188A1A7C3D4A7A1295BD597F35AD5EF7757796E6A8DB1CC1B922FF84E16` |
| `ffmpeg-vendor.lock.json` | 22461 | `227d346553ed03cb7a86aa97f119cd695192bc99c374eb6f8e02e41807e7325b` |
| `FFMPEG-VENDOR-MANIFEST.json` | 5059 | `9b43300c24a9f3a528d5cbd7b083e72bf859920625937ec254499980350a19de` |
| frozen 433-byte fixture model | 433 | `ba40b6afa29b810f6d45308bbd301e22da0528a2b4632fb7f3ffa5936d81d7bf` |
| real `yolov8n.onnx` | 12836451 | `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d` |
| H.264 `h264-1080p.mp4` | 3568966 | `8149ba73459342ee6515a14a591ea474e613edb3d9cf10d6afd81583452c8298` |
| H.264 manifest | 64613 | `9effeedf947c0f41d84467ee49d715afb5ac5fedc8603e7f8a846bceb9a7e839` |
| H.265 `h265-1080p.mkv` | 2672603 | `6e4cfcfb14744053d88ba6285948bc7b28ae38f8f7c770e0495a0d266abcfc51` |
| H.265 manifest | 64477 | `d067b51d6e05010f3ef21863597bef5395f3020a4135cb1c8838e1b3442fb54a` |

The package RID payload is 86091776 bytes with SHA-256
`0ec0ae4c8665b65ad8e47972370967d965b1e1b4163281e1387af3d4f01021ca`. It is not replaced by a
system FFmpeg discovery path.

## Frozen fixture qualification

Every row used exactly 60 pairs per codec, alternating direct-first/video-first execution and the
same frozen media bytes. The aggregate gate is at most 20% video pipeline overhead.

| Runtime | Codec | Overhead | Direct P50/P95/P99 ticks | Video P50/P95/P99 ticks |
| --- | --- | ---: | ---: | ---: |
| Managed JIT | H.264 | 0.544% | 16624 / 19377 / 35879 | 16497 / 19303 / 40689 |
| Managed JIT | H.265 | 2.314% | 15914 / 17771 / 26025 | 16578 / 18013 / 24650 |
| Managed AOT | H.264 | -0.808% | 24425 / 70796 / 88457 | 24436 / 48274 / 164916 |
| Managed AOT | H.265 | 15.984% | 24572 / 26730 / 55929 | 25156 / 28250 / 211216 |

The phase P50 values below are in decode/convert/queue-and-age/borrowed-preprocess/inference/
postprocess order. They are independent instrumentation counters; the paired overhead calculation
uses the public direct and video processing timing arrays.

| Runtime | Codec | Video phase P50 ticks |
| --- | --- | ---: |
| Managed JIT | H.264 | 25284 / 4975 / 323 / 14679 / 1671 / 41 |
| Managed JIT | H.265 | 54898 / 5651 / 147 / 14845 / 1662 / 16 |
| Managed AOT | H.264 | 25790 / 4977 / 246 / 22585 / 1828 / 15 |
| Managed AOT | H.265 | 60017 / 5244 / 190 / 23094 / 1967 / 17 |

## Real-model parity

The real model is kept separate from the 433-byte fixture contract. Each lane still compares all
direct/video boxes and retains all 60-pair timing, ownership, and fixture evidence for each codec.

| Runtime | Codec | Overhead | Direct P50/P95/P99 ticks | Video P50/P95/P99 ticks |
| --- | --- | ---: | ---: | ---: |
| Managed JIT | H.264 | 0.696% | 896579 / 932574 / 970295 | 903923 / 937036 / 1039459 |
| Managed JIT | H.265 | 1.960% | 906450 / 959964 / 972249 | 917967 / 1007653 / 1123950 |
| Managed AOT | H.264 | 0.542% | 961478 / 1057391 / 1115370 | 973058 / 1073064 / 1131909 |
| Managed AOT | H.265 | 1.971% | 941638 / 1457012 / 1571567 | 944096 / 1422895 / 1620014 |

The Native AOT benchmark publication used the benchmark-only setting
`-p:IlcInstructionSet=native`. The runtime evidence reports AVX2 and FMA as supported and
`Vector<float>.Count` as 8. Those host capabilities are part of this record and must not be inferred
for another CPU.

The bounded real-model Native AOT first-frame probe used a 180-second maximum and completed in
`0.1440966` seconds. It recorded 103945 model-load ticks, 101515 source-open ticks, 854 connected
ticks, and 1057499 first-detection ticks after the connected event. Public processing was 944811
ticks, the frame sequence was 1, and the report ended with zero current owned frames and bytes.

### Retained failed timeout

The earlier real-model Native AOT paired process remains part of the evidence as
`terminated-by-external-hard-cutoff`, with `passed: false` and `reportCreated: false`. PID 39384 was
CPU-active for at least 1510.4 seconds (1497.6 CPU seconds, 5 threads), had no completed codec, and
produced no paired report before the external cutoff. Later bounded and complete runs do not erase
that failed history or convert the old run into a performance result.

The corrected complete real-model Native AOT run did later finish 60 H.264 and 60 H.265 pairs under
the same hash-locked inputs. Its H.264 and H.265 phase P50 ticks, in the order above, were
`25641 / 5486 / 1042824 / 22765 / 939960 / 8512` and
`57516 / 5802 / 1443364 / 22603 / 912749 / 8757`.

## Contention and ownership

| Fresh streams | Processed frames | Aggregate frames/second |
| ---: | ---: | ---: |
| 1 | 60 | 268.591 |
| 2 | 120 | 586.362 |
| 4 | 240 | 1070.134 |

Peak ownership for the contention rows was respectively 2, 4, and 8 frames and 22998016,
45996032, and 91992064 bytes. Every row ended at zero current frames and bytes.

The real-model Managed JIT H.264 soak requested 600 seconds and ran for 605.4216963 seconds. It
included 1 reference pass and 109 completed measured passes, processing and comparing 6540 frames.
Every one of the 110 source/session opens was fresh, and 550 native handles were checked. Maximum
reported ownership was 2 frames with a 33554432-byte cap; the observed peak was 22998016 bytes.
All five failure counters were zero: stale detections, terminal retries, leaked handles, false
deadline releases, and ownership-cap excesses.

## Functional gates

Release qualification also retains the prior isolated package/AOT consumer result and the Web
Native AOT publish/start health result. These checks prove package loading and host startup rather
than a video throughput claim. The orchestrator verifies the approved archive before either
`-Preflight` or `-ValidateReportsOnly` accepts a run.

Use the retained-evidence gate without rerunning the long workloads:

```powershell
pwsh -NoProfile -File tools/video/qualify-yolo-video.ps1 `
  -PackageVersion <exact-version> `
  -FrozenPackagePath <exact-nupkg> `
  -ModelDirectory <frozen-fixture-model-directory> `
  -RealModelDirectory <real-model-directory> `
  -ApprovedVendorZip <approved-local-zip> `
  -ValidateReportsOnly
```

## Raw evidence inventory

The report files below are committed byte-for-byte from the retained artifact root.

| Report | Length | SHA-256 |
| --- | ---: | --- |
| `jit-paired.json` | 57152 | `f49dee5944e95e6c12ce4154d24f3a9b124bc3a073b009918bc0187ac0b4ab2f` |
| `aot-paired.json` | 57055 | `2de83fa383246f4f9bbc84082a098d2f0ba2cf20135f38be2b7747b51d39ddb3` |
| `real-yolov8n-jit-paired.json` | 58979 | `df0b7f86e2ba1c51cb3120db47cd2ab7252fc2f4b3a4e91603d31391d48ebea7` |
| `real-yolov8n-aot-timeout.json` | 1374 | `e46e0f054b5849e680b2db1491ecfec6e0409a14af983a81414be70968b2b2f7` |
| `real-yolov8n-aot-first-frame.json` | 3676 | `38949bd293878f55057d6fab0ef44a4a02cc391696d1765503bd0dcaa8b700e6` |
| `real-yolov8n-aot-paired.json` | 59237 | `1d96255d1982f392f49b6055c343bc66cfea4450f9d05f16111db917ec492541` |
| `jit-contention.json` | 47502 | `a6082f71833e68ce14a7358639cd86a3f4e53f2315954c2c108c1a9d4e76688b` |
| `soak-10m.json` | 3329 | `92705a358e2b7c2a8c95850c3af76476cbae92ce95d70bf9559970937f23c6aa` |
