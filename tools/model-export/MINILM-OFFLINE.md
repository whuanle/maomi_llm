# Offline MiniLM tools (D2)

These development tools never run from production Runtime. They require CPython 3.12 Windows x64 and the exact wheel hashes in `minilm-win-py312.lock`. The maintained entry imports the declared `gguf==0.19.0` package directly; it never imports an ignored research script or adds another environment to `sys.path`.

Create a dedicated environment and stage the locked wheels on a connected machine, then copy the wheelhouse to the offline machine:

```powershell
py -3.12 -m venv .venv-minilm
.venv-minilm/Scripts/python.exe -m pip download --no-deps --require-hashes -r tools/model-export/minilm-win-py312.lock -d wheelhouse
.venv-minilm/Scripts/python.exe -m pip install --no-index --find-links wheelhouse --no-deps --require-hashes -r tools/model-export/minilm-win-py312.lock
.venv-minilm/Scripts/python.exe -m unittest discover -s tools/model-export -p test_minilm_export.py -v
.venv-minilm/Scripts/python.exe tools/model-export/export_minilm_gguf.py --model-dir artifacts/models/embedding --output-dir exported-minilm --precision all
.venv-minilm/Scripts/python.exe tools/model-export/verify_minilm_gguf.py --model-dir artifacts/models/embedding --gguf-dir exported-minilm --output readback.json
.venv-minilm/Scripts/python.exe tools/model-export/export_minilm_gguf.py --model-dir artifacts/models/embedding --output-dir exported-minilm-repeat --precision all
.venv-minilm/Scripts/python.exe tools/generate_embedding_tokenizer_goldens.py --model-dir artifacts/models/embedding --output regenerated-tokenizer-goldens.json
```

`--no-deps` is intentional: the lock lists all packages used by these offline APIs and gguf's imported helpers. Tokenizers' remote Hugging Face Hub integration is not used or installed. No Transformers, Torch, safetensors library, ONNX or research environment is required. A minimal SHA-pinned safetensors F32/I64 parser reads this exact frozen source. `gguf`'s independent quantizer/reader is used only by developer verification/tests.

## Source acquisition and identity

`minilm_source.json` records the exact source repository, immutable revision, filenames, byte lengths, SHA256 and license. Acquire each file from:

`https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/<filename>`

Copy all five files into the explicit model directory. Validate length and SHA256 against `minilm_source.json` before accepting a cached file. The exporter checks every source again before decoding and fails closed on a missing, empty, wrong-length or wrong-hash file. It contains no downloader. This revision's model card declares Apache-2.0 and has no standalone LICENSE; preserve the pinned README, repository/revision attribution and Apache-2.0 notice when distributing. This does not assert a training-data license audit.

## Exact format and storage policy

`--precision` accepts `f32`, `f16`, `q8_0` or `all`; paths are explicit. Output names are `minilm-l6-v2-<precision>.gguf` plus `minilm-packed-manifest.json`. Existing outputs are refused, including the original F32 file. A multi-file export is not transactional; on failure, select a fresh output directory. Never overwrite original research or golden files.

The stable F32 export must reproduce SHA256 `a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f` / 91,317,984 bytes. Historical metadata/tensor order and compact JSON semantics are preserved. No timestamp or machine path is embedded. The historical F32 schema deliberately has no `maomi.schema_version`.

New closed profiles are `maomi.minilm-l6-v2.f16.v1` and `maomi.minilm-l6-v2.q8_0.v1`, architecture `maomibert`, schema version UInt32 1. All 40 learned rank-2 matrices, including three embedding tables and unused pooler, use the selected encoding; all 63 rank-1 biases/LayerNorm arrays remain F32. Physical row-major `[out,in]` order is unchanged; GGUF dimensions reverse to `[in,out]`. No Q4 execution profile is enabled.

Q8_0 is standard block32 / 34 bytes: F32 `d=maxabs/127`, zero-safe reciprocal, F32 multiply then round-nearest-away-from-zero, signed I8 values and little-endian fp16(d). Quantization version is UInt32 2. It is not maxabs/128 or round-to-even. Each Q8 row is a whole number of blocks. Manifest records every storage encoding/length/shape plus the source identity and actual output lengths/SHA256. `minilm-packed-assets.json` pins the accepted new assets separately from the historical six-model manifest and 342-file inventory.

The independent readback entry compares all 103 tensors / 22,713,216 elements: F16 against CPython `struct` half rounding, Q8 encoded bytes and dequantized values against gguf's reference ggml quantizer, F32 against exact source bits. It also checks map names, shapes, row-major bytes, metadata/config/tokenizer/vocabulary/integer IDs. Repeat export hashes must match.

## Tokenizer golden provenance

The maintained golden script now requires `--model-dir` and `--output`, verifies tokenizer.json length/SHA, and refuses existing output. Its changed generator SHA belongs in a newly generated output. The accepted `tests/Maomi.LLM.RealModel.Tests/EmbeddingTokenizerGoldens.json` intentionally retains the original D generator SHA and content. The exact original1979-byte generator source is preserved at [archive/generate_embedding_tokenizer_goldens.v1.py](archive/generate_embedding_tokenizer_goldens.v1.py), SHA256 `b44ca16be3577063fd59725e20ab14f03473550b55cc1212fb132cf42fb6d662`; its actual final CRLF is intentional. D2 regenerated to a separate evidence file and verified all 12 records, IDs, token pieces and truncation flags exactly unchanged. Historical expected IDs are never silently regenerated.

## Scope handed to K

This lock/source acquisition route covers this MiniLM export, readback and tokenizer golden generation only. It does not make all 342 historical blobs byte-rebuildable: historical logs/timing/platform/version/absolute-path/timestamp evidence needs an exact acquisition/pack/restore route distinct from numerical recomputation. K also owns stable OCR/Marian conversion/oracle tools, their larger dependency/license/source closures, RapidOCR wheel extraction, and OCR frozen-pixel fixture distribution. Preserve the original inventory and original hashes; do not refresh them from a recomputation.
