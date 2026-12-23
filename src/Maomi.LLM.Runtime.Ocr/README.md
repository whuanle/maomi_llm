# Maomi.LLM.Runtime.Ocr

Shared OCR contracts. Depends only on `Maomi.LLM.Runtime`.

Public types in `Maomi.LLM.Runtime.Models.Ocr`:

- `ImageView` and `ImagePixelFormat` describe borrowed Gray8/RGB24 pixels. `CopyPackedPixels` returns a new array containing the visible rows without padding or trailing storage. The caller owns that array.
- `OcrRecResult`: immutable text/character/probability snapshot; its public `Create` factory validates input and copies spans, so a family never exposes arena or mutable caller buffers.
- `IOcrRecognitionSession`: synchronous `Run(in ImageView, CancellationToken)` and disposal contract. Model families define preprocessing, shape bounds and confidence semantics.

This package has no model adapter, default registry, graph, dictionary, resize/normalization, CTC, DB geometry, OpenCV implementation or model resources. Referencing it does not enable any model.

Install `Maomi.LLM.Runtime.Ocr.Helper` when the caller needs encoded-image loading, Python-style
`Recognize(path/bytes/stream)` APIs or conversion to the formats in `Maomi.LLM.Image`.

For the existing frozen PP-OCRv4 implementation, reference [Maomi.LLM.Runtime.Ocr.PpOcrV4](../Maomi.LLM.Runtime.Ocr.PpOcrV4/README.md), import `Maomi.LLM.Runtime.Models.Ocr.PpOcrV4`, explicitly register `PpOcrV4Runtime.Adapter`, and use `CreatePpOcrV4RecSession()`. The former shared `OcrRuntime` / `OcrRecSession` API has been replaced by family-specific types; this is an explicit alpha source API migration.

[Family boundaries and Paddle format design](../../docs/models/ocr-family-modules.md) · OCR validation（本地资料）
