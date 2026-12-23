# Maomi.LLM.Runtime.Vision.StbImageSharp

This optional package adds PNG and JPEG inputs to `Maomi.LLM.Runtime.Vision.Yolo` using SkiaSharp. It does not download models and does not load `.pt` files; convert checkpoints with `tools/model-export/export_yolo_onnx.py` before runtime use.

```csharp
using Maomi.LLM.Runtime.Models.Vision.Yolo;

using var model = YoloRuntime.Load("models/yolov8n-onnx");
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

Encoded inputs are bounded to 4 MiB, width and height are bounded to 4096, and decoded RGB24 pixel data is bounded to 16 MiB. Decoding preserves packed row-major RGB24 order and fails with `InvalidDataException` for malformed, unsupported or oversized inputs. The byte array and memory overloads reuse up to four idle RGB24 buffers of at most 2 MiB each. Larger images use temporary buffers. Decode and inference run synchronously. Use a single `YoloSession` per concurrent request.
