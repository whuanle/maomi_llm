# Maomi.LLM.Runtime.Ocr.PpOcrV3

Use `using var ocr = PpOcrV3Runtime.Load(path);` for a single reusable recognition session. Install `Maomi.LLM.Runtime.Ocr.StbImageSharp` and import `Maomi.LLM.Runtime.Models.Ocr` to call `ocr.Recognize("line.png").Text`.

Native CPU recognition for these exact frozen profiles:

- `maomi.ppocrv3.rec.en.f32.v1`: 97 CTC classes, 275 nodes; model SHA256 `a830a844f333e351139942b7670051b258c50acd418e2f06fa7faf26ea8355d1`.
- `maomi.ppocrv3.rec.zh.f32.v1`: 6625 CTC classes, 275 nodes; model SHA256 `c27bc823e24d2d265c6e26c99769b207f248c1e124bb208438a83100b1603896`.

Register `PpOcrV3Runtime.Adapter` explicitly in ModelAdapterRegistry, load the corresponding `model-f32.gguf`, create an InferenceRuntime with the same loader.Budget and call `runtime.CreatePpOcrV3RecSession(model)`. Copy a synchronous Gray8/RGB24 ImageView with `PpOcrV3Runtime.Module.CopyImage(in image)`, then Submit the owned snapshot and await Completion. No ImageView is carried across await. No KV or old OCR session is allocated. Results are immutable caller-owned OcrRecResult snapshots.

Original ONNX/Paddle source files are offline provenance/reference assets; they are not directly accepted by the native Core loader. Arbitrary checkpoints, detectors, page geometry and PP4 profiles are not accepted by this package. Source/plan/map/dictionary and every weight payload are pinned and validated. PP3 English is an English recognizer; Chinese inputs are retained as deliberate unsupported-language quality probes, not advertised as supported Chinese recognition.

V3 owns the English and Chinese profiles and their dictionaries. `Maomi.LLM.Runtime.Ocr.PaddleCtc` executes both with the model's CPU mode, including AVX2 pointwise convolution and a scalar fallback. Core manages task identity, admission, scratch, cancellation and cleanup. OpenCV resize notices ship transitively. Model weights are external.
