# JevEmbed public API benchmark

This BCL-only .NET 10 executable references only `Maomi.LLM.Runtime.Embedding.JevEmbed`; Core and shared Embedding contracts are transitive. It has no internal access, test assembly, BenchmarkDotNet, download, prompt insertion or scoring API. JSON uses a source-generated serializer. Registering both explicit typed adapters permits only the two pinned derived F32 GGUF profiles. A Core safetensors reader does not make raw upstream checkpoints executable by this adapter.

From the repository root, build and run parser/path checks:

```powershell
dotnet build benchmarks/Maomi.LLM.JevEmbed.Benchmarks/Maomi.LLM.JevEmbed.Benchmarks.csproj -c Release --artifacts-path artifacts/jevembed-ben-build
pwsh -NoProfile -File benchmarks/Maomi.LLM.JevEmbed.Benchmarks/NegativeCli.ps1
```

After coordinating a timing window, run the finite Auto baseline, then a separate concurrency sample. Each JSON path must be new and outside the model root:

```powershell
$previousTieredCompilation = $env:DOTNET_TieredCompilation
try {
    $env:DOTNET_TieredCompilation = '0'
    dotnet artifacts/jevembed-ben-build/bin/Maomi.LLM.JevEmbed.Benchmarks/release/Maomi.LLM.JevEmbed.Benchmarks.dll --model-root G:/models/maomi-bench --json artifacts/jevembed-ben/auto-1x1.json --mode auto --sessions 1 --threads 1 --warmup 2 --iterations 5
    dotnet artifacts/jevembed-ben-build/bin/Maomi.LLM.JevEmbed.Benchmarks/release/Maomi.LLM.JevEmbed.Benchmarks.dll --model-root G:/models/maomi-bench --json artifacts/jevembed-ben/auto-2x2.json --mode auto --sessions 2 --threads 2 --warmup 2 --iterations 3
}
finally { $env:DOTNET_TieredCompilation = $previousTieredCompilation }
```

Both profiles run in order: Qwen2 Kalm-mini (896 dimensions), then Qwen3 0.6B (1024). `--profile qwen2|qwen3|both` selects an explicit subset. Required options are `--model-root` and `--json`. Optional defaults are `--mode auto`, `--profile both`, `--sessions 1`, `--threads 1`, `--warmup 2`, `--iterations 5`, `--validate-only false`. Modes accept `auto|scalar|avx2`; sessions/threads accept 1–8, warmups 1–100 and iterations 1–10,000. Validation accepts exactly `true|false`. Unknown, duplicate, missing or invalid arguments return 2. Required files must exist; length/SHA and support failures fail explicitly. Existing output paths, root/child reparse points, output reparse ancestors and output inside the model root are rejected before writing. Existing outputs are preserved. A missing pinned model under an admitted valid root writes a failed partial report with the exact model path and exit 2; no successful model runs are fabricated. Runtime failures also write a partial failure report. Unsafe output, invalid root and reparse admission failures create no report.

To publish a standalone native validator (Windows x64), then run the same public API gates without the timing sweep:

```powershell
dotnet publish benchmarks/Maomi.LLM.JevEmbed.Benchmarks/Maomi.LLM.JevEmbed.Benchmarks.csproj -c Release -r win-x64 -p:PublishAot=true --artifacts-path artifacts/jevembed-ben-native
artifacts/jevembed-ben-native/publish/Maomi.LLM.JevEmbed.Benchmarks/release_win-x64/Maomi.LLM.JevEmbed.Benchmarks.exe --model-root G:/models/maomi-bench --json artifacts/jevembed-ben/native-validate.json --mode auto --validate-only true
```

The three workloads are `hello world` (3 tokens including EOS), 15 space-separated `word` strings (16 tokens), and 63 such strings (64 tokens). Input UTF-8 SHA256, actual token count, dimensions and truncation status are recorded. Each result must be finite, have squared L2 norm within 1e-5 of 1, match its expected dimensions/tokens and have no truncation. A saved owned result must remain unchanged after later calls. These are consumer smoke gates; the frozen independent numeric suite remains the quality authority. The model accepts at most 1024 tokens; tokenizer raw and normalized input bounds are 65,536 UTF-8 bytes. This program adds no 1024-token timing sweep.

Each full immutable file is streamed through SHA256 before Inspect/Load. Verification, Inspect, Load, initial session creation and first Run have separate durations. File verification warms the OS page cache: Load/firstRun are not evicted-cache cold starts. Qwen2/Qwen3 and workload process order share earlier JIT and cache history. F32 weights/activations are distinct from ISA: dense operations use the selected Core GEMM, attention uses stable Scalar double reductions per head, and other helpers use F32/double reductions. FMA is explicitly disabled; actual selected ISA/FMA are reported. There is no GPU path.

One private session belongs to each dedicated worker. All warmups complete before a common start barrier, and the shared scheduler admits at most `--threads` concurrent compute operations. A raw latency includes time queued for compute. The runner preallocates a bounded sample region per worker (at most 80,000 total samples per workload); measured allocation surrounds only synchronous `Run`, excluding result checks and sample recording. Wall throughput includes timed harness and validation work. p50/p95/p99 use nearest rank across all raw samples. Small samples provide descriptive tails, with no tail SLO or speedup claim. Sessions are disposed after joining all workers, including partial construction/failure; the loaded model is then disposed and final reserved bytes/active sessions must both be zero.

Controlled model/session/high-water ledger values are policy accounting, separate from process RSS, private bytes, peak working set and CPU deltas. Process peak is cumulative; it is not a workload allocation limit. CPU name may be `unknown`; logical processor count, runtime/OS/architecture and effective environment variables for tiered compilation/PGO are recorded. This workspace has known background compilation/inference activity. Timing remains exploratory unless an independently documented window establishes otherwise; setting tiered compilation alone does not establish machine exclusivity. No isolated machine, stable quantization speedup or production tail-latency claim is made. Pinned export/source tooling is documented in `tools/model-export/JEVEMBED-OFFLINE.md`.
