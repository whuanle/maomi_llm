# Small embedding family benchmarks

Public Core Submit/Completion benchmark for the four frozen BGE/E5/GTE source checkpoints. References only production packages. No Python, Transformers, ONNX or download backend is invoked.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Embedding.Families.Benchmarks -c Release -- --root G:/models/maomi-bench --json artifacts/embedding-families-benchmark.json --sessions 1 --threads 1 --warmup 1 --iterations 4
```

Root and JSON output are required. JSON must be outside the model root. Options: sessions/threads 1..4, iterations 1..1000 and warmup 1..20. Each model verifies the entire source weight SHA256 before Load, then measures loading, first execution, and short/66-token/512-token workloads. A host-owned bounded Core runtime shares worker scratch across sessions. Kernels use Auto/FMA disabled; report the actual dispatch.

Process-wide GC allocation deltas include Core workers and bounded async benchmark bookkeeping. Report raw samples, nearest-rank p50/p95/p99, aggregate throughput, CPU time, controlled memory, process RSS and final resources. A model's native F16 source still computes F32; no FP16 GEMM claim is made. Full hashing warms OS file cache; load/first are process-order samples, not disk-cold or isolated qualification. Small samples/current background load are descriptive. Independent numeric and retrieval checks are in Maomi.LLM.Embedding.Families.Tests.
