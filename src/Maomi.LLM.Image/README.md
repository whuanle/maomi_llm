# Maomi.LLM.Image

Pure-managed, backend-agnostic raster decode coordination and raw pixel conversion for model
preprocessing. `Maomi.LLM.Image` has no codec or native package dependency. Supply an
`IImageDecoderBackend` explicitly, or reference the opt-in `Maomi.LLM.Image.SkiaSharp` package and
use `SkiaImageDecoder`. `Maomi.LLM.Runtime.Vision.Video` references this managed core only; it does
not reference SkiaSharp or the SkiaSharp backend package.

```csharp
using Maomi.LLM.Image;

static ImageBuffer DecodeWith(
    IImageDecoderBackend backend,
    string path,
    CancellationToken cancellationToken) => ImageDecoder.Decode(
    backend, path, ImagePixelFormat.Rgb24,
    new ImageDecodeOptions
    {
        MaximumEncodedBytes = 16 * 1024 * 1024,
        MaximumWidth = 8192,
        MaximumHeight = 8192,
        MaximumDecodedBytes = 96L * 1024 * 1024,
        MaximumDecodeWorkingBytes = 224L * 1024 * 1024,
    }, cancellationToken);
```

The SkiaSharp convenience facade selects the Skia backend without introducing global registration:

```csharp
using Maomi.LLM.Image;

ImageBuffer image = SkiaImageDecoder.Decode("document.png", ImagePixelFormat.Rgb24);
string backend = SkiaImageDecoder.BackendName;
```

Paths, byte arrays, `ReadOnlyMemory<byte>`, `ReadOnlySpan<byte>` and readable streams are accepted.
Stream overloads read from the current position and never dispose the caller's stream. Core validation
and stream-copy limits apply before the selected backend runs. Cancellation is checked before and
after backend decode; a backend's native codec call remains synchronous and cannot be interrupted.
`MaximumDecodedBytes` bounds the owned destination pixels. `MaximumDecodeWorkingBytes` separately
bounds the known pixel working set: the backend's RGBA intermediate, an optional orientation
intermediate, and the owned destination buffer. The Skia backend applies encoded EXIF orientation by default; set
`ApplyOrientation` to `false` for raw encoded pixels. Animated images decode `FrameIndex` (zero by
default), including the required prior-frame composition performed by SkiaSharp.

`ImageBuffer` owns packed pixels for queued work. The converter supports caller-owned row stride,
preserves image geometry and alpha when the destination includes an alpha channel, and composites
removed alpha onto the configured background color (black by default).

```csharp
using Maomi.LLM.Image;

var source = new ImageView(rgba, width, height, width * 4, ImagePixelFormat.Rgba32);
ImageBuffer rgb = ImageConverter.Convert(in source, ImagePixelFormat.Rgb24,
    new ImageConversionOptions(255, 255, 255));
```

Resize decoded or converted pixels with nearest or bilinear interpolation. Bilinear sampling uses
half-pixel coordinates (`align_corners=false`), and all packed channels are interpolated independently.
Three-channel packed formats (`Rgb24` and `Bgr24`) use separable double-precision interpolation:
horizontal rows are calculated once and two adjacent rows are reused across output rows. AVX2 packs
eight vertically interpolated values at a time on processor classes where that route is faster;
the scalar vertical route retains identical rounding semantics on other x86/x64 CPUs. Other packed
formats use AVX2 gathers for eight samples on supported CPUs, with exact double-precision correction
near rounding boundaries, and otherwise fall back to scalar interpolation. Tensor conversion
selects SIMD independently from resize.

```csharp
ImageBuffer resized = ImageResizer.Resize(image.View, 640, 640);
ImageTensorBuffer tensor = ImageTensorConverter.ToNchw(resized.View,
    [0.485f, 0.456f, 0.406f], [0.229f, 0.224f, 0.225f]);
```

`ToNchw` writes one image with shape `[1,C,H,W]` and canonical `R`, `G`, `B`, `A` planes. `ToNhwc`
writes `[1,H,W,C]` for channels-last runtimes. Both provide caller-owned `Span<float>` overloads.
`ImageTensorBuffer.Layout` records the choice, while
the compatibility `ToChw` methods produce the same storage as one-batch `NCHW`. Channel order is
independent of the packed source format. Use the `Span<byte>` and `Span<float>` overloads on hot
inference paths to reuse destination buffers. The library does not depend on TorchSharp or ONNX
Runtime. Four-channel
reorderings use AVX2 and opaque four-to-three conversions use SSSE3 when available; unsupported CPUs
retain a scalar path. Public consumers do not expose native pointers or require `unsafe` code. Each
concurrent request uses its own native Skia codec instance, so parallel throughput is caller-controlled.

`ImageProcessor` contains common model-input geometry operations. Crop and pad preserve row stride;
contain resize preserves aspect ratio without canvas padding; letterbox returns the canvas placement
and per-axis scale needed to restore OCR or detection coordinates. `Scale` retains the ideal
contain-fit ratio; use `ScaleX` and `ScaleY` after integer dimensions have been rounded.

```csharp
ImageBuffer centered = ImageProcessor.CenterCrop(image.View, 640, 640);
ImageBuffer fitted = ImageProcessor.ResizeToFit(image.View, 640, 640);
ImageLetterbox letterbox = ImageProcessor.Letterbox(image.View, 640, 640, 114);

int originalX = (int)((modelX - letterbox.Layout.Left) / letterbox.Layout.ScaleX);
int originalY = (int)((modelY - letterbox.Layout.Top) / letterbox.Layout.ScaleY);
```

All hot geometry and tensor APIs provide caller-owned destination overloads. Source and destination
buffers must not overlap. Cancellation is checked per row, except for the synchronous native decode
call itself, which can only be canceled before and after the codec operation.
