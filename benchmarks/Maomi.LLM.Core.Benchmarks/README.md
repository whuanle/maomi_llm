# Core loading allocation benchmark

This BCL-only public consumer references Core alone. It generates deterministic tiny F32 GGUF files with 64, 1024, 4096 and 16384 tensors. A synthetic adapter binds all tensors in reverse order and builds an empty constant owner. The files exercise container parsing, identity validation and mapping, not any real neural-network architecture.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Core.Benchmarks -c Release -- artifacts/core-load/report.json
```

Each operation warms up twice, then retains seven raw time/allocation samples. `inspect` and `load-dispose` include full file opening and disposal. The current-thread allocation measurement excludes report construction and fixture creation, but includes the parser and model owner. Every call requires zero final reserved bytes and active sessions. The conservative budget high-water can remain unchanged when actual allocations shrink.

Files are freshly written before their measurements and their pages are warm. Results do not measure disk cold start, page-cache eviction, large weight traversal, tokenizer creation, working-set limits or model inference. Runtime/OS/tiering are recorded. Do not infer real-model loading speedups directly from tensor count.

`Compare.ps1` compares preserved `before-core/before-bench/before-embedding` and corresponding `after-*` builds in an evidence directory. Run it from the repository root after constructing both sets. It pins only its own shell and children to affinity mask `0x1`, disables tiered JIT within that shell, runs each measurement sequentially and alternates version order. It restores both settings in `finally`. It uses the existing matrix and real MiniLM benchmark applications as well as this Core-only loader benchmark. See the 2026-12-09 performance report（本地资料）.
