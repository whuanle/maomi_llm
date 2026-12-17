# Community decision model qualification

Run from the repository root with .NET 11, Windows x64 AVX2, the pinned models under `G:/models/maomi-bench` and frozen independent fixtures under `artifacts/jevos-inference-migration/20261209-model-expansion-01a25920`.

```powershell
$r='artifacts/jevos-inference-migration/20261209-model-expansion-01a25920'
dotnet build tests/Maomi.LLM.CommunityDecision.Tests -c Release --artifacts-path "$r/my-tests-build"
$test="$r/my-tests-build/bin/Maomi.LLM.CommunityDecision.Tests/release/Maomi.LLM.CommunityDecision.Tests.dll"
dotnet $test --suite tokenizer
dotnet $test --suite native
dotnet $test --suite v5
dotnet $test --suite resources
dotnet $test --suite native-resources
dotnet $test --suite edges
dotnet $test --suite facades
dotnet publish tests/Maomi.LLM.CommunityDecision.Tests -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=avx2 --artifacts-path "$r/my-aot-build" -o "$r/my-aot"
& "$r/my-aot/Maomi.LLM.CommunityDecision.Tests.exe" --suite all
```

Use a fresh stage path when an earlier executable is running. Never share these outputs with another chat. `native` contains Verdict/Watt, `verdict`/`watt` select one; `facades` invokes actual named public Choose/Score methods and checks independent probabilities and expected level. Run the CPU benchmark separately with `--suite native-cpu`. JevOS v5 full numerical qualification takes several minutes; 161 binary cases include independent hidden probes. The task conformance suite deterministically adapts the existing v4 public-API conformance source into intermediates without editing that source. No friend assembly access.

References use original source weights and pinned upstream/tokenizer implementations, with no C# predictions. Fixed gates: logits <=.01, probabilities <=.002, hidden absolute <=.003 and cosine >=.99999; JevOS embedding <=1e-6. Errors and first failed diagnostic logs remain in artifacts. `edges` independently verifies literal marker sanitization and reported upstream field truncation, including numerical parity for a391-token packed request.

Use `native-resources` for the Verdict and Watt resource checks alone. `resources` also checks JevOS v5. Resource tests cover concurrent model/session/task attribution, actual CPU admission, Busy, queued and executing cancellation, timeout recovery, invalid input/program recovery, budget refusal, snapshots, owner closure and drain, plus two architectures sharing one Core runtime. Final reserved bytes, active sessions, CPU permits and queued operations must all be zero.

Package-only consumption lives in `../Maomi.LLM.CommunityDecision.PackageConsumer`; exact commands, results, limits and binary hashes are in the report（本地资料）.

Generate extended references with `tools/community-decision-reference/extend.py --output <fresh-directory>` using the existing offline Python environment and pinned upstream source files. Set `MAOMI_DECISION_REFERENCE` to the reference directory and run `--suite extended` for Verdict JSON/chunks and Watt 512/513/1024/8192 through both original containers and GGUF. Long requests have a 20-minute deadline. Set `MAOMI_DECISION_OUTPUT` to a fresh directory for each run.

Use `--suite watt-gguf` or `--suite watt-native` for the four Watt cases only. On Windows, `DECISION_CPU_MASK` optionally sets the process affinity. Timings cover submission through completion. SHA-256 covers the ordered FP32 logits. Only compare hashes across builds with identical weight format and CPU policy. Run `dotnet run -c Release --project tests/Maomi.LLM.WattFlash.Cpu.Tests` for synthetic parity and fallback tests without model files.

No-model regression and explicit model lane are separated by tools/test-community-decision.ps1; an explicitly requested real lane fails when fixed assets are missing. Current source/binary stage bindings and observed results are in docs/models/community-decision-integration-2026-12-09.md.
