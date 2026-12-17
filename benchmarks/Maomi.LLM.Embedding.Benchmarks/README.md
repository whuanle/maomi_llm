# Embedding loading compatibility and CPU benchmarks

Standalone .NET 11 / BCL-only executable referencing **Maomi.LLM.Runtime.Embedding.MiniLM**, with Core and shared Embedding contracts transitively. It registers only `MiniLmEmbeddingRuntime.Adapter`, supports native AOT, and calls the public `Inspect`, `Load`, `CreateMiniLmEmbeddingSession` and `Run` APIs. It never invokes Python, ONNX or another inference backend. This follows the existing repository benchmark dependency policy.

The explicit [matrix](models.json) covers one small 22.7M-parameter model, MiniLM-L6-v2, in three independently pinned GGUF precisions, plus the two existing JevEmbed source checkpoints. **Three precisions are not three model architectures.** Qwen2/Qwen3 safetensors remain expected rejection cases: Runtime now parses their native container, but no Qwen architecture adapter is registered, so the expected error is `UnsupportedArchitecture`. MiniLM F32 native safetensors loading is validated separately in the native loading suite（本地资料）. An exit code of zero means every expectation passed, including deliberate rejections. Inspect `status` for actual inference support.

Prepare the existing immutable exports in the user's model directory without overwriting different files:

The current expectations are copied to `embedding-matrix-v2.json`; the previous `embedding-matrix.json` is retained with its historical Core/container behavior.

```powershell
pwsh -NoProfile -File benchmarks/Maomi.LLM.Embedding.Benchmarks/PrepareModels.ps1 -SourceGgufRoot artifacts/models/gguf -ModelRoot G:/models/maomi-bench
```

For another machine, supply the pinned exports using [the offline export instructions](../../tools/model-export/MINILM-OFFLINE.md). The large JevEmbed files must also be supplied at the manifest paths, with exact SHA256. The runner downloads nothing, searches no alternate directories, verifies full file lengths and streamed hashes, and rejects relative traversal, rooted and reparse paths. Missing assets fail rather than silently skipping a model.

Run from the checkout root:

```powershell
dotnet build benchmarks/Maomi.LLM.Embedding.Benchmarks -c Release
dotnet benchmarks/Maomi.LLM.Embedding.Benchmarks/bin/Release/net11.0/Maomi.LLM.Embedding.Benchmarks.dll --model-root G:/models/maomi-bench --manifest benchmarks/Maomi.LLM.Embedding.Benchmarks/models.json --json artifacts/embedding-validation/auto.json --mode auto --warmup 2 --iterations 20

# Same loading and API checks without timing workloads:
dotnet benchmarks/Maomi.LLM.Embedding.Benchmarks/bin/Release/net11.0/Maomi.LLM.Embedding.Benchmarks.dll --model-root G:/models/maomi-bench --manifest benchmarks/Maomi.LLM.Embedding.Benchmarks/models.json --json artifacts/embedding-validation/compatibility.json --validate-only true

# Parallel requests, one private session per caller, two shared CPU permits:
dotnet benchmarks/Maomi.LLM.Embedding.Benchmarks/bin/Release/net11.0/Maomi.LLM.Embedding.Benchmarks.dll --model-root G:/models/maomi-bench --manifest benchmarks/Maomi.LLM.Embedding.Benchmarks/models.json --json artifacts/embedding-validation/concurrent.json --sessions 4 --threads 2 --iterations 5

pwsh -NoProfile -File benchmarks/Maomi.LLM.Embedding.Benchmarks/NegativeCli.ps1
```

`--mode auto|scalar|avx2`, `--sessions 1..8`, `--threads 1..8`, `--warmup 1..100`, `--iterations 1..10000`, and `--validate-only true|false` are optional. Root, manifest and JSON output are required. Duplicate/unknown options fail. FMA is explicitly disabled to compare kernels. `threads` limits simultaneously running requests; it does not split one transformer request across multiple cores. There is no GPU path in this adapter.

F32/F16/Q8 describe **weight storage**. Linear layers multiply/accumulate F32 values; packed weights decode to bounded F32 blocks before arithmetic. This is not native FP16 or integer GEMM. Scalar and AVX2 refer to the selected CPU GEMM implementation; transformer reductions/normalization/pooling also contain scalar and double-precision work. Quantization reduces files and mapped weight accounting, but decoding can cost latency.

Compatibility checks include normalized finite 384-vectors, empty text, Chinese/accents, literal PAD, exact 256-token boundaries, truncation, strict rejection/recovery, pre-cancel/recovery, snapshot ownership, same-mode F32 cosine gates (.999 F16 / .995 Q8), and zero final reserved bytes/session slots. These precision comparisons do not replace independent quality validation:

```powershell
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite embedding --assets artifacts/model-research --models artifacts/models
```

This suite compares all final vectors and hidden states against frozen independent source arrays, checks all six layers, tokenizer goldens and full retrieval rankings; it also exercises deterministic cancellation/disposal/schema gates.

The benchmark separately reports SHA verification, inspection, load, session creation and first inference. Each supported precision runs 4-, 66-, and 256-token inputs. Dedicated workers warm up before a shared start barrier, each owning a session. Raw per-call milliseconds and caller-thread allocation counts are retained; nearest-rank p50/p95/p99 and aggregate requests/tokens per second are derived from those samples. Since production MiniLM now executes on Core workers, raw sample allocation counters only describe the blocking caller. `managedBytesPerRun` instead uses the process-wide allocation delta across the timed barrier divided by completed calls, including worker allocations and bounded harness/validation bookkeeping. `loadManagedBytes` and `firstManagedBytes` also include every thread. Run timing comparisons without concurrent jobs in this process. CPU permits are shared across callers. Exceptions cancel and join all workers before sessions dispose.

`CreateMiniLmEmbeddingSession`/`Run` now exercise the production Core program, with an owned bounded runtime per compatibility facade. Concurrent hosts can use the shared-runtime `CreateMiniLmEmbeddingSession` extension and `Submit`, demonstrated by the public consumer. This benchmark keeps its synchronous entry so before/after comparisons cover the same public call. Current migration and fresh before/after results（本地资料）.

File hashes warm the OS cache. Load and first values are process-order samples, not disk-cold measurements; first inference occurs after Load and session construction and may include JIT. Subsequent precision cases share process/JIT history. Small sample p95/p99 describe this run, not a latency guarantee. Fixed order, CPU frequency and background work affect comparisons. Use a fresh process and temporarily set `DOTNET_TieredCompilation=0` for a more controlled JIT run; restore your environment afterward. Runtime/OS/ISA/FMA/CPU identity are recorded. Controlled memory is budget accounting, while RSS/private bytes cover the whole process and can include previous cases. All output vectors remain caller-owned.

Native AOT example:

```powershell
$savedOs = $env:OS
try {
    if (-not $env:OS) { $env:OS = 'Windows_NT' }
    dotnet publish benchmarks/Maomi.LLM.Embedding.Benchmarks -c Release -r win-x64 -p:PublishAot=true --artifacts-path artifacts/embedding-validation/aot-build -o artifacts/embedding-validation/aot
} finally { $env:OS = $savedOs }
artifacts/embedding-validation/aot/Maomi.LLM.Embedding.Benchmarks.exe --model-root G:/models/maomi-bench --manifest benchmarks/Maomi.LLM.Embedding.Benchmarks/models.json --json artifacts/embedding-validation/aot.json --validate-only true
```

The portable native binary may select Scalar even on an AVX2 CPU; report the actual mode. Measured results and verification evidence: 2026-12-08 report（本地资料）.
