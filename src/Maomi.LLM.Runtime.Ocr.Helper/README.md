# Maomi.LLM.Runtime.Ocr.Helper

Simple convenience APIs for encoded images and OCR pixel conversion. Keep this package outside the
core OCR contract so callers that already own Gray8/RGB24 pixels do not pull in an image decoder or
native assets.

```csharp
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Ocr;

OcrImage image = OcrImage.Load("invoice.png");
OcrRecResult result = session.Recognize(image);

ImageBuffer rgba = image.AsView().ConvertTo(Maomi.LLM.Image.ImagePixelFormat.Rgba32);
```

`Recognize` accepts a file path, encoded byte array, readable stream or `OcrImage`. Streams remain
caller-owned. The package references `Maomi.LLM.Image` and `Maomi.LLM.Runtime.Ocr`; model-family
packages remain independent choices.
