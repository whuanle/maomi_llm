# YOLO ONNX fixtures

`generate_graph_fixtures.py` creates small deterministic opset 17 graphs for the operator paths used by Ultralytics YOLO exports: two- and three-output `Split`, non-last-axis `Softmax`, static `Shape` → `Gather` → integer arithmetic → `Slice`, `Resize` with an omitted ROI plus the exporter-emitted `cubic_coeff_a=-0.75` attribute, and a 640×640 session fixture with fixed `[1,6,2]` output.

The fixtures contain no trained model weights and are not model-quality fixtures. They are generated locally from constant graph declarations with `onnx` 1.17-compatible Python and exercise Runtime.Onnx numerically in `YoloOnnxGraphTests`. `yolo_session_fixed.onnx` also exercises `YoloRuntime` and the optional ONNX Runtime loader, metadata, preprocessing, graph execution, coordinate restoration and session lifecycle.

No real YOLO `.pt` or trained ONNX model was available in the local model roots during Task 5. A one-off 640×640 YOLO11n graph was synthesized from the installed Ultralytics `yolo11n.yaml` with random, untrained parameters and probed out of tree. That graph was 10,674,421 bytes with SHA-256 `deb73f3db81e260fa4ed825cc0bb3f1b53673825fdc58dd9be8107c20d91be88`. Runtime.Onnx compiled all 408 nodes and produced a finite `[1,84,8400]` FP32 tensor using a 29,520,512-byte workspace. The file is not checked into Git and remains synthetic graph evidence, not trained-model quality acceptance.

## Frozen real-model acceptance

`yolo-real-model-acceptance.json` is copied with the test executable and contains no trained weights, encoded images or full floating-point tensors. Its SHA-256 is `76c66686792c8cb1de1cf1ba82b2c90882fb33fe49b0eb6414b9b6b8f4ca9ed9`. It freezes the real-model binding and expected output: source `.pt` SHA-256 `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`, ONNX SHA-256 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`, input `[1,3,640,640]`, output `[1,84,8400]`, confidence `0.25`, IoU `0.45`, and maximum detections `300`. For each image it also stores the encoded-image SHA-256, dimensions, independently measured tensor-parity values and the ordered frozen boxes.

Manifest tolerances are `0.001` for every box coordinate, `0.00001` for confidence, input maximum absolute difference `0`, and output maximum absolute difference `0.001`. The manifest parser rejects hashes, shapes, options, dimensions, tensor parity or boxes outside this bounded contract, and the normal test suite exercises malformed-manifest paths.

| Case | Image SHA-256 | Dimensions | Accepted repeated result | Tensor parity |
| --- | --- | --- | --- | --- |
| bus | `bf5a9f8f6a89bb2ec24dff2121b2614344e76abc8a884bc66a46689ac0ee39c6` | 810×1080 | 5 exact repeated runs, 5 boxes | input mismatch `0`, input max abs `0`, output max abs `0.000579833984375` |
| zidane | `6c2f6c030c660af02e1827b63e34ecd9045afd4751fd02abb760e06db6bbe7bf` | 1280×720 | 5 exact repeated runs, 3 boxes | input mismatch `0`, input max abs `0`, output max abs `0.0008544921875` |

The reviewed benchmark [`artifacts/yolo-benchmark/onnxruntime-v1.json`](../../../artifacts/yolo-benchmark/onnxruntime-v1.json), SHA-256 `41FC378B60C777E6B9BA81F9AB05F3C96D1858FBDB1E6889D44C07D2AC00F95D`, repeats the optional ONNX Runtime public `Detect` pipeline across warmup, component, serial and independent-session phases. `correctness.checkedRuns` is 98 for each image, and every detection is checked against this frozen manifest before exact repeated-sequence equality; it is not repeat-only self-comparison. The report uses sanitized basenames and allowlisted metadata. All other `artifacts/yolo-benchmark/` output remains ignored, and only this JSON is narrowly unignored. No weights, encoded images or model files are committed.
