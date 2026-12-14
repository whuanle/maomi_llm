# Detector v2 empty-ROI representation repair

The original detector v1 research GGUF files retain their original bytes and hashes. Both contain physical F32 tensor `t137` with extent `[0]`, which the strict GGUF reader correctly rejects. Logical empty ROI is valid ONNX semantics; recognition v1 is unaffected.

`export_ocr_det_v2.py` uses Python standard library only. It accepts only the two pinned original files, preserves all nonempty tensor names, relative offsets, F32 payload bytes and original plan UTF8 bytes, and removes only the zero-byte directory entry. New metadata profiles are `maomi.ppocrv4.det320.f32.v2` and `maomi.ppocrv4.det640.f32.v2`, with UInt32 `maomi.schema_version=2`. The embedded plan remains the original frozen v1 computation; v2 versions its GGUF constant representation.

The only empty constant is `p2o.helper.constant.141`. `maomi.empty_constants` is exactly `{"p2o.helper.constant.141":{"dtype":"float32","logical_shape":[0]}}`; its map entry is `{"empty_metadata":"p2o.helper.constant.141","logical_shape":[0],"source_dtype":"float32"}`. It has no physical tensor or mapped read. Empty names/types/shapes and additional entries are rejected. Remaining202 tensors retain their original `tN` names, including the hole at `t137`.

The separate [manifest](ocr-det-v2-assets.json) records source and derived lengths/SHA, plan and map SHA. These supplement the original342-file inventory; no original pin is regenerated. Apache-2.0 source/model attribution and notices remain applicable; this representation repair creates no new training-data rights.

From the checkout root, choose new output directory and manifest paths:

```powershell
python tools/model-export/export_ocr_det_v2.py --source-dir artifacts/models/gguf --output-dir artifacts/p5-e/reproduce --manifest artifacts/p5-e/reproduce-manifest.json
# Clean offline development environment installed with --require-hashes from
# minilm-win-py312.lock (gguf0.19.0/NumPy2.5.4); Runtime has no Python dependency.
& artifacts/p4-d2/venv/Scripts/python.exe tools/model-export/verify_ocr_det_v2.py --source-dir artifacts/models/gguf --derived-dir artifacts/p5-e/reproduce --evidence-dir artifacts/model-research/ocr --manifest tools/model-export/ocr-det-v2-assets.json --output artifacts/p5-e/reproduce-readback.json
```

The exporter refuses existing files. A failed multi-file export can leave already-created files and must be rerun into a new directory; it never replaces existing assets. Independent readback uses GGUF0.19 and NumPy, not the exporter. It checks every nonempty tensor against original GGUF and static NPZ, all logical/physical shapes/types, exact empty semantics, complete map, plan bytes and static ONNX source SHA. It performs no inference. A second export directory produced identical hashes in Package E.

Original source/export/oracle environment and license promotion remains Package K closure under `artifacts/p4-reproducibility-audit.md`. These tools require explicitly supplied, pinned local inputs and do not download or search for assets.

Quality follow-up: Python optimization previously removed assertion-based integrity checks in these tools. Those checks now raise explicit exceptions in normal and optimized execution. Both positive exports retain the exact model hashes above; corrupt source/derived payloads fail without a success report, including when a test-local derived SHA is updated. See `test_ocr_tool_integrity.py` and `artifacts/p5-e/tool-integrity-fix/REPORT.md`. Original accepted models and historical E binary/source manifests are unchanged; revised tool hashes are a separate delta.
