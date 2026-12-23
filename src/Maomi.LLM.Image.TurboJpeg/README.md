# Maomi.LLM.Image.TurboJpeg

Opt-in JPEG decoding for Windows x64 and Linux x64. Reference the project directly or install the matching locally packed NuGet package.
It uses the native TurboJPEG 3.2.2 binaries from `TurboJpeg.Wrapper.Native.win-x64`
and `TurboJpeg.Wrapper.Native.linux-x64` 3.2.2.1. The existing SkiaSharp and core
projects do not depend on this project. No default decoder is changed.

## Reuse the output buffer

```csharp
using Maomi.LLM.Image;

// For source images up to 1920 × 1080 pixels. Give each worker its own buffers.
byte[] rgba = new byte[1920 * 1080 * 4];
float[] tensor = new float[3 * 640 * 640];
foreach (string path in paths)
{
    using var stream = File.OpenRead(path);
    ImageView image = TurboJpegImageDecoder.DecodeInto(stream, rgba, out bool usedTurboJpeg);
    ImageLetterboxLayout layout = ImageTensorConverter.LetterboxToNchw(in image, tensor, 640, 640);
    // Consume tensor and layout before processing the next image.
}
```

`DecodeInto` accepts a stream or a `ReadOnlySpan<byte>` and defaults to RGBA32.
An undersized or overlapping buffer throws. Discard its contents on failure. For an
owned RGB24 result, use `ImageDecoder.Decode(TurboJpegImageDecoder.Instance, path)`.

## Decode large JPEGs directly to a tensor

```csharp
using Maomi.LLM.Image;

float[] tensor = new float[3 * 640 * 640];
using var stream = File.OpenRead("frame.jpg");
TurboJpegTensorResult result = TurboJpegImageDecoder.DecodeToNchw(
    stream, tensor, 640, 640, useNativeScaling: true);
ImageLetterboxLayout layout = result.Layout;
// Map the model center back to the original image.
double modelX = 320, modelY = 320;
double x = (modelX - layout.Left) / layout.ScaleX;
double y = (modelY - layout.Top) / layout.ScaleY;
```

`DecodeToNchw` accepts a stream or encoded bytes and defaults to full-resolution decode.
Pass `useNativeScaling: true` to enable fractional IDCT downscaling. This changes the
pixel values. Check model accuracy on representative inputs before opting in.
The decoder selects the smallest supported image covering the original letterbox content.
It rents temporary RGBA storage from the shared array pool and returns it after conversion.
The pool can retain more bytes than the active pixels use. SkiaSharp fallback uses an owned
full-resolution image.

For example, a 3840×2160 JPEG can decode to 960×540 before interpolation to 640×360
with 140 rows of padding on each side. `DecodedWidth`, `DecodedHeight` and `IsScaled`
describe the intermediate image. Use `Layout` for coordinates, including when the
intermediate dimensions were rounded up. The source width, height and decoded byte
limits still apply to the original RGBA image. The working byte limit checks the active
RGBA buffer after native scaling. It excludes the tensor, pool rounding and codec heap.

## Format and deployment limits

For OCR models with their own preprocessing, `DecodeForResize(bytes, 320, 48,
out bool isScaled, useNativeScaling: true)` returns an owned RGB24 intermediate.
The model still performs its final resize, normalization and padding. See the
[PP-OCRv4 and YOLOv8n benchmarks](../../benchmarks/Maomi.LLM.Image.ModelBenchmarks/README.md).

- The native path handles ordinary 8-bit lossy RGB, YCbCr and grayscale JPEGs decoded
  to three or four channels. It uses the default accurate IDCT and smooth upsampling.
  Pixel equality was measured on flower_photos. Test other JPEG profiles with your data.
- Gray8 output, nonzero frame indices, other file formats, CMYK/YCCK, lossless JPEGs
  and other sample precisions use SkiaSharp when identified. With orientation enabled,
  any JPEG containing the EXIF signature takes the SkiaSharp path. This conservative
  check may also route an unrotated image to SkiaSharp.
- JPEG warnings, corrupt data and scans above the native limit of 500 can fail decoding.
  Decoder errors propagate. The output byte limits cover pixel buffers, not the full
  native codec heap. Cancellation is checked around synchronous native decoding.
- Publish for `win-x64` or `linux-x64` and retain both SkiaSharp and TurboJPEG native
  assets. A missing or incompatible native library is a deployment error. This project
  is currently excluded from NuGet packing.
