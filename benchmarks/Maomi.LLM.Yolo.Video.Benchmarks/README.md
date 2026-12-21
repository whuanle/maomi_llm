# YOLO video benchmark

This executable produces paired managed JIT/AOT video evidence, a bounded real-model first-frame probe, exact 1/2/4-stream contention evidence, and a managed JIT lifecycle soak. It does not promise a fixed FPS target.

The launcher selects `win-x64` or `linux-x64` from the host. Linux Native AOT uses the available C
compiler (`gcc` by default, override with `MAOMI_YOLO_VIDEO_CPP_COMPILER`). It publishes and runs the
same exact-RID package payload as the corresponding JIT report.

Run the schema and gate checks:

```powershell
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- --self-test
```

Run one fresh managed process per lane:

```powershell
dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- `
  --paired-overhead --model <model-directory> --report artifacts/yolo-video/jit-paired.json

pwsh -NoProfile -File tools/video/run-yolo-video-benchmark.ps1 `
  -Runtime Aot -ModelDirectory <model-directory> `
  -ReportPath artifacts/yolo-video/aot-paired.json

dotnet run --project benchmarks/Maomi.LLM.Yolo.Video.Benchmarks -c Release -- `
  --contention --model <model-directory> --report artifacts/yolo-video/jit-contention.json
```

Run the real-model AOT first-frame probe. The launcher publishes with
`IlcInstructionSet=native`, records the actual AVX2/FMA/vector state, and kills
the child process tree if it exceeds the hard 180-second maximum:

```powershell
pwsh -NoProfile -File tools/video/run-yolo-video-benchmark.ps1 `
  -Runtime Aot -Mode RealModelFirstFrame `
  -ModelDirectory <yolov8n-model-directory> `
  -ReportPath artifacts/yolo-video/real-yolov8n-aot-first-frame.json `
  -ProbeTimeoutSeconds 180
```

Run the real-model H.264 soak with fresh one-shot video sessions and sources:

```powershell
pwsh -NoProfile -File tools/video/run-yolo-video-soak.ps1 `
  -ModelDirectory <yolov8n-model-directory> -DurationSeconds 600 `
  -ReportPath artifacts/yolo-video/soak-10m.json
```

The soak uses true monotonic elapsed time and finishes the in-progress 60-frame
fixture pass after the requested duration. Every pass compares frame sequence,
probe sequence, and boxes against the untimed reference pass, while checking
terminal reads, native-handle closure, unexpected frame releases, and both frame
ownership caps. The report succeeds only for managed JIT with zero stale detections,
terminal retries, leaked handles, false deadline releases, and ownership cap excesses.

Paired rows require exactly 60 direct/video samples for each codec, frozen fixture correctness, alternating direct-first/video-first execution, nearest-rank percentiles, and no more than 20% aggregate video-processing overhead. Contention rows use exactly 60 H.264 frames per stream at 1, 2, and 4 streams.

## Verified evidence

Windows evidence used Windows 10.0.26300, `win-x64`, an Intel Core i5-13600KF with 20 logical
processors, .NET SDK 11.0.100, and workstation GC in interactive/concurrent mode. Native AOT used
ILC 11.0.0. The frozen test model is 433 bytes with SHA-256
`ba40b6afa29b810f6d45308bbd301e22da0528a2b4632fb7f3ffa5936d81d7bf`. The corresponding Windows
FFmpeg package is 0.1.5 with SHA-256
`4c4cf470193b93e27601fa79c930424e4b8cd94dd85c671c3595ece6a8b2191d`.

Linux x64 package, file, RTSP, JIT/AOT consumer, and paired benchmark evidence is recorded in
[`yolo-video-linux-x64`](../../docs/benchmarks/yolo-video-linux-x64/README.md). The Linux gate is
separate from the Windows real-model contention and soak evidence; a 433-byte integration model is
not presented as a real YOLO latency result.

### Frozen fixture qualification

| Runtime | Codec | Overhead | Direct P50/P95/P99 ticks | Video P50/P95/P99 ticks |
| --- | --- | ---: | ---: | ---: |
| Managed JIT | H.264 | 0.544% | 16624 / 19377 / 35879 | 16497 / 19303 / 40689 |
| Managed JIT | H.265 | 2.314% | 15914 / 17771 / 26025 | 16578 / 18013 / 24650 |
| Managed AOT | H.264 | -0.808% | 24425 / 70796 / 88457 | 24436 / 48274 / 164916 |
| Managed AOT | H.265 | 15.984% | 24572 / 26730 / 55929 | 25156 / 28250 / 211216 |

Every qualification row used exactly 60 direct/video pairs and passed the 20% aggregate gate. The internal video phase P50 ticks, in decode/convert/queue-and-age/borrowed-preprocess/inference/postprocess order, were:

| Runtime | Codec | Video phase P50 ticks |
| --- | --- | --- |
| Managed JIT | H.264 | 25284 / 4975 / 323 / 14679 / 1671 / 41 |
| Managed JIT | H.265 | 54898 / 5651 / 147 / 14845 / 1662 / 16 |
| Managed AOT | H.264 | 25790 / 4977 / 246 / 22585 / 1828 / 15 |
| Managed AOT | H.265 | 60017 / 5244 / 190 / 23094 / 1967 / 17 |

### Real-model diagnostic

The separate `yolov8n` diagnostic used a 12,836,451-byte model with SHA-256 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`. It retained all 60-pair timing, ownership, fixture hash, and direct/video box-parity checks, but intentionally did not apply the 433-byte fixture's box expectations.

| Runtime | Codec | Overhead | Direct P50/P95/P99 ticks | Video P50/P95/P99 ticks |
| --- | --- | ---: | ---: | ---: |
| Managed JIT | H.264 | 0.696% | 896579 / 932574 / 970295 | 903923 / 937036 / 1039459 |
| Managed JIT | H.265 | 1.960% | 906450 / 959964 / 972249 | 917967 / 1007653 / 1123950 |
| Native AOT | H.264 | 0.542% | 961478 / 1057391 / 1115370 | 973058 / 1073064 / 1131909 |
| Native AOT | H.265 | 1.971% | 941638 / 1457012 / 1571567 | 944096 / 1422895 / 1620014 |

Exact direct/video box parity passed for all warmup and measured managed JIT and Native AOT frames. The earlier pre-fix paired Native AOT diagnostic did not produce a performance report: PID 39384 remained CPU-active for at least 1,510.4 seconds with five threads, emitted no codec-completion line, and was terminated by its external cutoff. That saved timeout evidence explicitly has `passed: false` and `reportCreated: false` and is retained as historical pre-fix evidence.

The follow-up one-frame Native AOT probe used `IlcInstructionSet=native` and a 180-second hard process deadline. It completed in 0.1440966 seconds: model load 10.395 ms, H.264 source open 10.152 ms, connected 0.085 ms, and first detection 105.750 ms from the connected event. Public processing was 94.481 ms. Runtime evidence reports AVX2 and FMA supported with `Vector<float>.Count` equal to 8. The frame sequence, frozen fixture bytes, and final ownership were verified; peak ownership was 2 frames / 22,998,016 bytes and final ownership was zero.

The corrected full real-model Native AOT diagnostic then completed all 60 H.264 and 60 H.265 pairs. Both codecs preserved exact direct/video box parity and passed the 20% aggregate video-processing gate. The runtime evidence again reports `native`, AVX2/FMA enabled, and `Vector<float>.Count` equal to 8; final ownership was zero. The internal H.264 and H.265 video phase P50 ticks, in decode/convert/queue-and-age/borrowed-preprocess/inference/postprocess order, were `25641 / 5486 / 1042824 / 22765 / 939960 / 8512` and `57516 / 5802 / 1443364 / 22603 / 912749 / 8757`.

### Contention and ownership

Managed H.264 contention completed 60, 120, and 240 frames across 1, 2, and 4 fresh streams at 268.591, 586.362, and 1070.134 aggregate frames/second. The corresponding peak ownership was 2/4/8 owned frames and 22,998,016/45,996,032/91,992,064 bytes; every row ended at zero. The paired reports also ended with zero current owned frames and bytes.

The real-model managed JIT H.264 soak ran for 605.4216963 seconds, completed 109 measured 60-frame passes, and processed 6,540 frames. Stale detections, terminal retries, leaked handles, false deadline releases, and ownership-cap excesses were all zero. Peak ownership was 2 frames / 22,998,016 bytes and final ownership was zero.

The ignored local raw reports and their SHA-256 values are:

- `artifacts/yolo-video/jit-paired.json` — `f49dee5944e95e6c12ce4154d24f3a9b124bc3a073b009918bc0187ac0b4ab2f`
- `artifacts/yolo-video/aot-paired.json` — `2de83fa383246f4f9bbc84082a098d2f0ba2cf20135f38be2b7747b51d39ddb3`
- `artifacts/yolo-video/jit-contention.json` — `a6082f71833e68ce14a7358639cd86a3f4e53f2315954c2c108c1a9d4e76688b`
- `artifacts/yolo-video/real-yolov8n-jit-paired.json` — `df0b7f86e2ba1c51cb3120db47cd2ab7252fc2f4b3a4e91603d31391d48ebea7`
- `artifacts/yolo-video/real-yolov8n-aot-timeout.json` — `e46e0f054b5849e680b2db1491ecfec6e0409a14af983a81414be70968b2b2f7`
- `artifacts/yolo-video/real-yolov8n-aot-first-frame.json` — `38949bd293878f55057d6fab0ef44a4a02cc391696d1765503bd0dcaa8b700e6`
- `artifacts/yolo-video/real-yolov8n-aot-paired.json` — `1d96255d1982f392f49b6055c343bc66cfea4450f9d05f16111db917ec492541`
- `artifacts/yolo-video/soak-10m.json` — `92705a358e2b7c2a8c95850c3af76476cbae92ce95d70bf9559970937f23c6aa`

The report RID payload inventory is the five exact native FFmpeg modules for the current host RID.
The executed source vendor manifest is reported and validated separately. Throughput is measured,
not a promised 25–30 FPS service target.
