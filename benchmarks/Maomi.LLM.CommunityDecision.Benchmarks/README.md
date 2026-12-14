# Public decision task benchmark

From the repository root:

```powershell
$r='artifacts/jevos-inference-migration/20261209-model-expansion-01a25920'
dotnet build benchmarks/Maomi.LLM.CommunityDecision.Benchmarks -c Release --artifacts-path "$r/my-benchmark-build"
dotnet "$r/my-benchmark-build/bin/Maomi.LLM.CommunityDecision.Benchmarks/release/Maomi.LLM.CommunityDecision.Benchmarks.dll" 3 "$r/my-benchmark.json"
```

Arguments are warm iteration count (0..100, default3) and output JSON. The first fixed CC0 routing request runs through public production task APIs for all three profiles; probabilities/argmax are checked against independent references, TaskIds must differ, and final resource counters must be zero. No model-semantic dummy operation is timed. Model load, first task, every warm task, process-wide managed allocations, process CPU time, RSS, controlled bytes and kernel selection are retained.

First task includes scratch initialization; load is measured separately. Managed allocation includes worker-thread allocations and is not total native/mapped memory. Controlled budget reservations are not RSS. Three warm samples are descriptive only. Model rendering and forward counts differ (JevOS three binary passes, Verdict state+three option passes, Watt one packed pass); equal business input is not equal neural work. Shared CPU/model/AOT jobs can overlap and prevent stable speedup or isolation/capacity conclusions. Model quality is separately measured on the original fixed60 cases. See the report（本地资料）.

Central 0.2 packages and explicit CLI are now registered; current qualification is in docs/models/community-decision-integration-2026-12-09.md. Extended tests additionally record 512/513/1024/8192 context workspace, managed allocations, RSS and wall time for GGUF/native paths. Shared-host overlapping work is recorded; these are observations, not stable speedup or isolated capacity measurements.
