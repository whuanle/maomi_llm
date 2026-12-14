# M2M100 CPU translation benchmark

Run from the repository root in PowerShell. Supply a new artifacts directory for each build.

```powershell
$build = 'artifacts/marian-inference-migration/20261209-01a25999/community-native/m2m100/acceptance/benchmark-build'
dotnet build benchmarks/Maomi.LLM.M2M100.Benchmarks -c Release --artifacts-path $build -p:NuGetAudit=false
dotnet "$build/bin/Maomi.LLM.M2M100.Benchmarks/release/Maomi.LLM.M2M100.Benchmarks.dll" G:/models/maomi-bench 3
```

Each profile uses its pinned full-file digest and a fresh loader. Load time includes file hashing, mapping, validation and constants initialization. Session creation includes the synchronous facade's private one-worker runtime. Every iteration translates “Hello, world!” from English to Chinese, checks the complete frozen output and prints the start-to-EOS IDs. The first request and all warm requests are timed independently. Generated tokens per second divides generated tokens including EOS by total request time, which includes encoding, decoding and publication. The decoder start token is excluded.

Managed allocation uses process-wide `GC.GetTotalAllocatedBytes(true)` and includes inference workers. Controlled bytes are the engine's accounting measure. All measurements run under shared host CPU load. There is no prior native M2M100 baseline or isolated capacity measurement.
