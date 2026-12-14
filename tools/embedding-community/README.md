# Popular small community encoders

Models are separate from the source tree, under `G:/models/maomi-bench`. `models.lock.json` records exact revisions, lengths, SHA256 and declared source licenses. All five selected checkpoints are ungated; multilingual E5 declares MIT and the other four declare Apache-2.0. Weights are not packed into NuGet.

Acquisition is reproducible and refuses differing existing files:

```powershell
python tools/embedding-community/acquire.py --inventory artifacts/embedding-community-current-20261209/selected-inventory.json
```

Reference tooling is independent Python CPU code, never called by the production packages. This round used Python 3.12, torch 2.8.0+cpu, transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.3.5 and sentencepiece 0.2.1 in an isolated venv. `AutoModel` uses built-in classes, `local_files_only=True`, `trust_remote_code=False`, eager attention and F32 computation (including expansion of source BF16).

The canonical tokenizer is the pinned `tokenizer.json`, with single-request padding disabled and the family token bound applied. The reference executes it directly through `tokenizers`. Transformers 5.27 `AutoTokenizer` reconstructs XLM-R pre-tokenizers/added tokens and changes whitespace behavior; using it unconditionally would change this source-file contract. Preliminary evidence is retained separately. `qualified-final/` is the authoritative oracle directory. The initial and final 29-record numerical corpora have identical IDs and vectors for every model (`oracle-comparison.log`); the 267 edge cases specifically test serialized tokenizer rules.

```powershell
$python = 'artifacts/embedding-community-current-20261209/reference-venv/Scripts/python.exe'
& $python tools/embedding-community/reference.py --output artifacts/embedding-community-current-20261209/qualified-final/reference
& $python tools/embedding-community/tokenizer_cases.py
dotnet run --project tests/Maomi.LLM.Embedding.Community.Tests -c Release -- --root G:/models/maomi-bench --reference artifacts/embedding-community-current-20261209/qualified-final/reference --json artifacts/embedding-community-current-20261209/result.json --suite all --mode auto
```

Golden directories are immutable; select a fresh output for a new reference run. `freeze_catalog.py` is a maintainer generator for intentionally updating the closed source schema, not runtime discovery. `create_test_harness.py` was the initial scaffold and refuses to overwrite existing source files; subsequent tests are maintained directly.

Public NuGet verification uses `verify_packages.py` with a fresh artifact output/cache and explicit package version. It compares eight expanded DLL payloads with their nupkg bytes before running the full public consumer. Production packages use no friend access.

Report: `docs/benchmarks/popular-community-embeddings-2026-12-09.md`. Live HF API snapshots, pinned configs, independent oracles, per-build logs and package receipts are in `artifacts/embedding-community-current-20261209/`.
