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

## Reuse RGB24 storage

When a worker handles one document at a time, give the worker its own RGB24 buffer.
The existing `Load` overloads continue to return images with independent storage.

```csharp
using Maomi.LLM.Runtime.Models.Ocr;

byte[] rgb = GC.AllocateUninitializedArray<byte>(16 << 20);
foreach (byte[] encoded in documents)
{
    OcrImage page = OcrImage.LoadInto(encoded, rgb, cancellationToken);
    foreach (var box in detector.Detect(page.AsView(), cancellationToken))
    {
        var crop = page.Crop(box.X, box.Y, box.Width, box.Height);
        var result = recognizer.Recognize(crop, cancellationToken);
        Console.WriteLine(result.Text);
    }
}
```

Reserve at least three bytes per pixel. A 16 MiB buffer covers the decoder's full
RGB24 limit. A smaller buffer is sufficient when dimensions are known. The same
4096-pixel axis limits and EXIF orientation rules apply as for `Load`. Keep the
encoded input separate from the destination. Invalid data, cancellation or an
undersized destination can leave partial bytes in the buffer. Ignore them.

The returned image, all crops and views, and zero-degree rotations borrow the
written prefix. Finish every reader, including concurrent recognition of crops,
before modifying, reusing or returning the memory. A second decode can overwrite
earlier images immediately. Use a separate buffer for each active page. If an
image must outlive its worker, use `Load` or take an owned pixel snapshot.

The helper does not clear the unused tail. It excludes those bytes from the
returned image and all crops. A caller that transfers storage to another trust
boundary is responsible for clearing it before transfer.

## Optional sideways line recognition

For an RGB line crop and the v4 FP32 48×320 recognizer, call
`reader.RecognizeWithRotation48x320(crop, cancellationToken)`. Keep the session
exclusive for the duration of the call. This helper fits the entire crop to
the canvas when necessary. It tries both quarter turns only for tall crops
(width at least 4, height at least 1.2 times width) with empty output or
confidence below 0.70. It can run up to three inferences. It does not handle
upside-down lines or rearrange upright, vertically stacked characters.
The standard Run method and page pipeline remain unchanged.
