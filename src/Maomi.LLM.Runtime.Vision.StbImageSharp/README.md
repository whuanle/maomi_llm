# Maomi.LLM.Runtime.Vision.StbImageSharp

This compatibility package adds raster inputs to `Maomi.LLM.Runtime.Vision.Yolo` through
`Maomi.LLM.Image`. Skia-backed decoding supports JPEG, PNG, WebP and other Skia raster formats.
The package ID is retained for source and NuGet compatibility; StbImageSharp is no longer used.
It does not download models or load `.pt` files; convert checkpoints with
`tools/model-export/export_yolo_onnx.py` before runtime use.

```csharp
using Maomi.LLM.Runtime.Models.Vision.Yolo;

using var model = YoloRuntime.Load("models/yolo11n-onnx");
using var session = model.CreateSession();
IReadOnlyList<YoloBox> boxes = session.Detect("camera.jpg");
```

`Detect` also accepts `byte[]`, `ReadOnlyMemory<byte>` and a readable `Stream`. A stream is read from its current position and remains owned by the caller.

```csharp
byte[] upload = ReadUpload();
IReadOnlyList<YoloBox> boxes = session.Detect(upload, new YoloOptions
{
    ConfidenceThreshold = 0.3f,
    IouThreshold = 0.45f,
    MaxDetections = 100,
});
```

Encoded inputs are bounded to 4 MiB, width and height are bounded to 4096, and decoded RGB24
pixel data is bounded to 16 MiB. Decoding preserves packed row-major RGB24 order and fails with
`InvalidDataException` for malformed, unsupported or oversized inputs. Decode and inference run
synchronously; use a single `YoloSession` per concurrent request.
