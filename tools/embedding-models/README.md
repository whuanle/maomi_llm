# Frozen small embedding source assets and independent reference

The four selected checkpoints are BAAI/bge-small-en-v1.5, BAAI/bge-small-zh-v1.5, intfloat/e5-small-v2 and thenlper/gte-small. `models.lock.json` pins repository revisions and SHA256/length for every acquired file. Large learned weights are not committed or packed. Original source cards, pooling config and MODEL-SOURCE.json receipts remain in each G:/models/maomi-bench model directory. All four model cards declare MIT; upstream attribution is in the family packages.

The acquisition command verifies official LFS SHA256 for weights and Git blob identities for small source files. It retries transient transport failures and never replaces different existing assets. `upstream-inventory.json` is the saved official HF API metadata used for the original acquisition.

```powershell
python tools/embedding-models/acquire.py --root G:/models/maomi-bench --inventory artifacts/embedding-small-models-20261209/upstream-inventory.json --lock tools/embedding-models/models.lock.json
```

`reference.py` uses a separate CPU-only Transformers installation with local_files_only, trust_remote_code=False and eager attention. It independently derives tokens, hidden-state samples, normalized vectors and complete eight-document retrieval rankings from original safetensors. Native F16 weights are converted to F32 before reference computation to match the C# accumulation contract. Python never runs in production. Exact reference dependency versions are saved in the evidence directory; use a new output directory to regenerate, as existing references are immutable.

```powershell
artifacts/embedding-small-models-20261209/reference-venv/Scripts/python.exe tools/embedding-models/reference.py --root G:/models/maomi-bench --lock tools/embedding-models/models.lock.json --output artifacts/embedding-small-models-new-reference
```

Gates fixed before comparison: vector max absolute error <=1e-4 and cosine >=.99999; selected hidden values for every layer <=.001; exact token IDs/truncation; exact complete independent retrieval rankings; eight-pair retrieval smoke-test Recall@1 >=.75. This small fixed corpus is a compatibility/regression test, not MTEB or broad model-quality qualification.
