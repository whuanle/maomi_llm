# Community translation source compatibility checks

Independent .NET 10/BCL executable referencing Core only. This project verifies the five pinned source models selected on 2026-12-09, complete asset hashes, Safetensors headers/config architecture, the current Core Inspect/Load rejection baseline, and final resource counts. It does not provide inference or claim translation quality.

```powershell
dotnet run --project tests/Maomi.LLM.Translation.Compatibility.Tests -c Release --artifacts-path artifacts/marian-inference-migration/20261209-01a25999/community-translation/build -- G:/models/maomi-bench/translation-community-20261209.lock.json artifacts/marian-inference-migration/20261209-01a25999/community-translation/compatibility.json
```

The catalog must contain exactly the pinned five repositories/revisions and every downloaded asset. Missing files, altered hashes/lengths, incomplete downloads, changed model types and unexpected native Load behavior fail. No model is skipped. Small files are also verified against their upstream Git blob ID; LFS weights are checked against full upstream SHA256. JSON output says `nativeInferenceSupported=false` even when `baselinePassed=true`.

Current expectation: four valid Safetensors sources with unsupported architectures; original M2M100 PyTorch `.bin` is an unsupported container. Future native adapters need their own production family projects and independent tokenizer/numeric/translation quality gates; update this baseline deliberately when such support ships. No remote Python, pickle, ONNX or model code is executed by this test.

Solution and central CI registration are deferred to the integrating chat. This project has no Core or series friend access.
