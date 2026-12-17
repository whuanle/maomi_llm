# Translation ben

Independent .NET 11/BCL executable referencing Core and Translation only. The shared `Maomi.LLM.Benchmarks --translation` route remains compatible.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Translation.Benchmarks -c Release -- --translation G:/models/maomi-bench/opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf --json artifacts/translation/manual.json --text "The server uses TCP port 8080." --iterations 10 --warmup 2 --mode auto --threads 1 --sessions 1 --max-new-tokens 160
```

`--corpus` accepts up to 1024 JSONL rows with `id` and `source`. `--timeout-seconds` defaults to 600. Duplicate/unknown/out-of-range options fail. Reports retain raw predictions, complete token sequences, hashes, actual ISA, hardware/runtime, load/session/first timings, nearest-rank hot percentiles, tokens/s, allocations, CPU/RSS/private bytes and post-unload reservations.

`--translation <path> --compatibility-probe true --json <report>` reports container/architecture status and attempts actual Load without inference. Probe exit 0 means the report completed; use `loadSupported` and `loadError` to decide executable support. `python tools/model-bench/translation.py --stage compatibility --source-only` probes original sources without rerunning model quality or timing. Current HY safetensors is format-valid with unsupported architecture; PyTorch `.bin` remains an unsupported container.

`--threads` limits concurrent whole requests, not intra-op matrix threads. Hashing warms OS cache before load. First invocation is not evicted-cache latency. Small-sample tails and shared-host timings are exploratory. Validation and offline sweep/scoring commands（本地资料）.

## Inference migration

The default benchmark now uses a host-owned InferenceRuntime and independent-request translation sessions. `--execution inference` is the default; `--execution sync` measures the synchronous compatibility facade over the same production program. Programs/routes outside TranslationBenchmark are unchanged.

Use a unique Release artifacts path while other chats build:

```powershell
dotnet run --project benchmarks/Maomi.LLM.Translation.Benchmarks -c Release --artifacts-path artifacts/marian-inference-migration/<unique>/build -- --translation G:/models/maomi-bench/opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf --json artifacts/marian-inference-migration/<unique>/bench.json --text "The server uses TCP port 8080." --iterations 3 --warmup 1 --mode auto --threads 1 --sessions 1 --max-new-tokens 160 --execution inference
```

Reports include controlled bytes after session creation and final budget/session/task counts. Per-sample allocations are now process-wide because computation runs on Core workers; concurrent samples may overlap. The hot aggregate uses the process allocation delta and includes instrumentation. Historical per-sample thread-only allocations are not comparable, although historical hot aggregate measurements used process-wide deltas. Session timing includes host runtime creation. First-call allocation includes lazy Core scratch; old session construction eagerly allocated its arena. All measurements on this workstation have shared CPU load and cannot establish isolated capacity or stable speed changes.
