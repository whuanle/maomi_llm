# CPU microbenchmarks, JEV and OCR sessions

For Embedding-specific loading, compatibility and public `MiniLmEmbeddingSession.Run` measurements, use the independent [Maomi.LLM.Embedding.Benchmarks](../Maomi.LLM.Embedding.Benchmarks/README.md) project. Its pinned matrix targets `G:/models/maomi-bench` and distinguishes executable MiniLM profiles from rejected source checkpoints.

OCR uses the separately registered `OcrRuntime.Adapter` and the public raw-image API:

```powershell
dotnet run --project benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks -c Release -- --ocr-model G:/models/maomi-bench/_engine-baseline/pp-ocrv4/rec-f32.gguf --json artifacts/ocr.json --iterations 30 --warmup 3 --threads 1 --sessions 1 --mode auto
dotnet run --project benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks -c Release -- --ocr-catalog G:/models/maomi-bench/catalog.lock.json --json artifacts/ocr-compatibility.json --require-executable true
& tools/model-bench/run_ocr.ps1 -Iterations 30 -Warmup 3
python tools/model-bench/summarize_ocr.py --results artifacts/ocr-ppocrv4-family/bench
```

The sweep stages existing frozen PP-OCRv4 assets into the model root, checks source-file hashes, snapshots the built binaries, and runs twelve new processes (scalar/auto × CPU limits 1/2/4 × sessions 1/2). Its `build.json` captures source, binary, data and environment identifiers. The two CPU=1/session=1 runs evaluate all twelve Gray8/RGB24 cases; other rows use `--quality smoke` to check only the fixed timed line. Standalone `--ocr-model` defaults to `--quality full`. OCR reports actual load/session creation, first Run, raw warm timing samples and nearest-rank p50/p95/p99, wall throughput, CPU, allocations, process memory, ledger and unmodified predictions. `--iterations` is per session. Fixed warm input is line-0 Gray8; quality covers six independent synthetic texts, not page OCR.

OCR graph execution currently uses scalar kernels in every dispatch mode. `--threads` limits simultaneous requests; it does not parallelize a single graph. The sweep temporarily disables tiered compilation and restores the caller's environment afterward. Hashing warms file cache before Load; first inference is a fresh-model/process call, not OS cache eviction. Unsupported sources retain null performance metrics; strict compatibility exit 3 means an intact checkpoint is not executable. See OCR validation（本地资料） for the actual measured scope.

BCL-only executable; no benchmark package or inference dependency. Run from the repository root:

For module-isolated JEV loading checks and the real local community-model compatibility matrix, use [Maomi.LLM.Jev.Benchmarks](../Maomi.LLM.Jev.Benchmarks/README.md). The shared executable also accepts `--jev-compatibility <model> --expect supported|rejected --metadata-mb 16 --json <report>`.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Benchmarks -c Release -- --provider all --mode auto --threads 2 --sessions 2 --duration-ms 1000 --json artifacts/benchmark.json
dotnet run --project benchmarks/Maomi.LLM.Benchmarks -c Release -- --provider gemm --mode scalar --threads 1 --sessions 1 --width 512 --outputs 2048 --batch 16 --duration-ms 1000 --json artifacts/marian-shape-scalar.json
```

Providers: `jev` runs the actual mapped reference GGUF plus filename embedding, state update and owned result; `load` loads/maps/unloads; `cancel` measures already-cancelled JEV admission (not running-cancel latency); `gemv`/`gemm` use native F32; `f16`/`q8`/`q4` use encoded GEMM. Quantized rows use GGUF ne0 blocks of 32. `all` runs these eight providers sequentially. Later model adapters can add explicit providers in `BenchmarkApp.Measure`.

`--mode scalar|auto|avx2`, `--fma auto|disabled|required`, `--threads` (shared active compute limit), `--sessions` (concurrent requests), `--duration-ms`, `--warmup`, `--width`, `--outputs`, `--batch`, `--model`, `--json` all take one value. Duplicate/unknown options fail. Default matrix dimensions 384→1536 with batch 16 represent MiniLM FFN; 512→2048 represents Marian FFN, without claiming either full model is implemented. Each session has its own output and activation; weights are shared. No whole-tensor dequantization/pack cache exists.

Each provider records its first invocation separately, then performs explicit warmup per session. This first value is a provider/process cold sample, **not OS-cache eviction**. Measured timing includes dispatch, shared budget admission, request queues and JEV snapshot creation. p50/p95/p99 are upper bounds from a fixed 2048-bin logarithmic histogram (approximately 1% bin width, minimum 0.1μs, maximum approximately 70 seconds); latency samples are retained without unbounded arrays. Histogram instrumentation affects throughput, particularly sub-microsecond operations. Deadline is shared by requests, and all started work joins before reporting. A run may exceed requested duration by the last operation's latency.

JSON records model SHA-256, runtime/OS/architecture, ISA selection, FMA policy, duration/warmup, dimensions and deterministic synthetic seed, throughput, first/hot latencies, total managed allocation over all request threads, controlled highwater, current controlled bytes after unload, CPU active highwater, process CPU time, RSS/peak RSS/private memory and checksum. Managed allocation includes bounded benchmark tasks/infrastructure and actual JEV snapshots; it is not a claim that a whole inference allocates zero. Native/encoded kernels themselves use bounded stack scratch and no heap. Matrix payloads reserve controlled bytes before allocating; benchmark object headers/histograms, loader scheduler infrastructure, .NET/ThreadPool stacks and OS mappings are separate from controlled tensor/session bytes. `load` is parser/mapping I/O, so compute highwater can remain zero.

For reproducible JIT comparisons, run warmed processes repeatedly, optionally temporarily setting `DOTNET_TieredCompilation=0` in the current process. Restore the variable afterward. Default NativeAOT targets its portable ISA baseline and may compile AVX2 availability to false even on an AVX2 host: auto then uses scalar, while forced AVX2 returns `UnsupportedInstructionSet`. An explicitly ISA-specialized publish can exercise intrinsics, but requires that ISA on every deployment CPU. Never relabel such a binary as portable. See `docs/benchmarks/simd-validation.md` for actual measured profiles.

Full Marian inference is available with `--translation <gguf> --json <report>`; the independent [Maomi.LLM.Translation.Benchmarks](../Maomi.LLM.Translation.Benchmarks/README.md) has only Core/Translation dependencies. Existing synthetic GEMM providers remain microbenchmarks. Translation catalog inference uses one warmup and five measured samples, with raw dedicated ben reports preferred for inference comparisons.
