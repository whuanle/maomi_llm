# Maomi.LLM.Image benchmark

[图片解码、缩放、颜色转换、YOLO 预处理与多核性能，含 OpenCV 等五类对照](vision-2026-12-23.md)

[PP-OCRv4 and YOLOv8n inference with native JPEG downscaling](../Maomi.LLM.Image.ModelBenchmarks/README.md)

[Native JPEG downscaling to 640×640, throughput, memory and pixel error](scaled-jpeg-2026-12-21.md)

[TurboJPEG vs SkiaSharp on Intel and AMD](turbojpeg-2026-12-21.md)

[JPEG decode and planar resize results on Intel and AMD](jpeg-planar-2026-12-21.md)

This benchmark uses `Maomi.LLM.Image.SkiaSharp` to decode JPEG and PNG files, then checks all
seven `Maomi.LLM.Image` pixel conversions against an independent scalar implementation.
`--include-end-to-end` also measures RGBA decode plus RGB conversion and a separate model-input
pipeline. The latter reports RGB24 decode, 640×640 letterbox, normalized NCHW conversion and the
full pipeline independently. It checks RGB24 against the two-step path and records the final
tensor SHA-256. Encoded bytes and reusable output buffers are prepared outside timed sections.

[AMD AVX-512 vs AVX2](amd-avx512-2026-12-21.md) · [AMD Linux fused SIMD results](amd-linux-2026-12-21.md) · [Intel Windows fused results](windows-x64-2026-12-21-fused.md) · [Decode and resize optimizations](windows-x64-2026-12-21-optimized.md) · [Original baseline](windows-x64-2026-12-21.md)

```powershell
powershell.exe -NoProfile -File benchmarks/Maomi.LLM.Image.Benchmarks/download-fixtures.ps1

dotnet run --project benchmarks/Maomi.LLM.Image.Benchmarks -c Release -- `
  artifacts/image-benchmark/input `
  artifacts/image-benchmark/result.json 30 5 --include-end-to-end
```

The input directory is not committed. The reference run uses OpenCV `samples/data` JPEG/PNG files
and PngSuite fixtures mirrored under `gagern/pngjs2`; the exact encoded bytes are identified by
`artifacts/image-benchmark/input/SHA256SUMS.txt`. Set `DOTNET_EnableAVX512=0` to retain AVX2
and check `avx512_f_supported` and `avx512_vbmi_supported` in the JSON report.
Use `DOTNET_EnableAVX2=0` for a comparison
that retains SSSE3. To exercise the CPU detection fallback, set both
`DOTNET_TieredCompilation=0` and `DOTNET_EnableHWIntrinsic=0` before launching the process.

## Large dataset

For decoder comparisons, use `decode-reuse` or `model-input-fused` followed by
`skia` (default) or `turbo`. Both modes rent a 1 MiB RGBA buffer per worker.
The report records `decoder` and the number of images actually using TurboJPEG
in `turbo_images`. Use `--verify-turbo <directory> <output.csv>` to compare
full RGBA buffers and export tensor hashes outside the timed region.

The large fixture is TensorFlow's public `flower_photos` dataset: 3,670 JPEG files in a
228,813,984-byte archive. The download script uses resumable byte ranges, verifies the complete
archive SHA-256, and extracts the original dataset without modifying its images.

```powershell
powershell.exe -NoProfile -File `
  benchmarks/Maomi.LLM.Image.Benchmarks/download-large-fixtures.ps1 -Segments 24

dotnet run --project benchmarks/Maomi.LLM.Image.Benchmarks -c Release -- `
  --dataset artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos `
  artifacts/image-benchmark/result-flowers.json 1,8,14,20 both conversion
```

Use the final optional argument (`file`, `buffered`, or `both`) and a single concurrency degree to
capture isolated process measurements. `file` is the lower-allocation production path and feeds
each encoded image directly to the Maomi decoder. `buffered` separates file-read timing but retains the
encoded byte array until decoding finishes. Reports contain stage CPU time, image and pixel
throughput, allocations, GC collections, peak process working set, and peak managed memory.

Use `model-input` as the final argument to measure a production-style pipeline: RGB decode,
640×640 letterbox, and normalized RGB CHW tensor creation. Decode, letterbox and tensor stage CPU
times are reported separately, and all letterbox/tensor output buffers come from `ArrayPool<T>`.

Use `model-input-reuse` for the same pipeline with `SkiaImageDecoder.DecodeInto`. Each worker
rents a 1 MiB RGB24 buffer for the flower dataset. Larger inputs require a larger buffer.

`model-input-fused` uses the same 1 MiB per-worker rental for RGBA32 pixels, then calls
`ImageTensorConverter.LetterboxToNchw` directly. It reports the combined transform time under
`fused_milliseconds_aggregate`. This mode requires four bytes of scratch space per source pixel.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Image.Benchmarks -c Release -- `
  --dataset artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos `
  artifacts/image-benchmark/result-flowers-model-input.json 8 file model-input
```

## Windows x64 result

Three isolated-process repeats of `file` mode on the 3,670-image dataset were run on a 14-core
Intel i5-13600KF. The same machine and conversion pipeline previously produced the StbImageSharp
results in `artifacts/image-benchmark/repeats-simd/`; the Skia reports are in
`artifacts/image-benchmark/repeats-skia-isolated/`.

- DOP 8: 1,947.6 to 3,061.5 images/s, 1.57x; managed allocation 464,726 to 428,005 bytes/image.
- DOP 14: 2,018.9 to 2,753.6 images/s, 1.36x; managed allocation 467,637 to 431,108 bytes/image.
- DOP 20: 1,844.0 to 2,534.7 images/s; peak working set 232.6 to 256.6 MiB, so it is not recommended.
- DOP 8 is the default recommendation. Decode remains roughly 91% of aggregate CPU stage time.

Skia's native working buffers are not included in managed allocation counters. Peak process working
set therefore rises at DOP 8 from 96.5 to 118.2 MiB. These figures cover Windows x64 only; Linux x64
must be measured on the target host before publishing deployment SLAs. ARM is outside scope.

## Model-input resize optimization

Five isolated-process repeats on the 14-core Intel i5-13600KF used the 3,670-image TensorFlow
`flower_photos` dataset with .NET 11, DOP 8 and the production `file` + `model-input` pipeline.
Three-channel packed resize now caches horizontally interpolated source rows, processes two packed
pixels per horizontal iteration, and uses AVX2 for the vertical merge.

- Throughput: 2,386.8 to 2,616.9 images/s, 2,521.5 images/s average.
- Aggregate resize CPU: 3,656.7 ms average, 32.2% of decode + resize + tensor stage CPU.
- Decode and tensor conversion account for 46.5% and 21.4% respectively; resize is no longer the
  largest stage.
- Average peak working set is 402.4 MiB in the current backend-split benchmark build.
- The previous gather path measured 1,444.6 images/s and 12,500.8 ms resize CPU on average.
- The final path improves throughput 74.5% and reduces aggregate resize CPU 70.7% versus gather.
- Compared with the preceding cached AVX2 route, throughput rises 25.6% and resize CPU falls 46.5%.

Every optimized result kept checksum `4862054`; scalar parity tests cover all packed formats,
up/downsample ratios, single-pixel sources, odd strides, and reuse across adjacent output rows.
Reports are stored as `artifacts/image-benchmark/resize-horizontal-unroll2-*.json` and the
comparison reports as `preprocess-intel-gather-*.json`.

## Decode memory optimization

The model-input file path now uses an exact or growing `ArrayPool<byte>` buffer instead of a
`MemoryStream` expansion copy, and the Skia backend references that encoded span while its codec is
active instead of making an `SKData` copy. RGBA/BGRA decode targets write directly into the owned
`ImageBuffer` allocation. On Windows, other non-oriented targets up to 16 MiB of RGBA working space
decode into a bounded private `ArrayPool<byte>` and are converted from a borrowed `ImageView`;
larger images, EXIF-oriented images and non-Windows hosts retain the native `SKBitmap` path to avoid
adding large managed arrays.

Five isolated Windows x64 runs of the final private-pool path averaged 2,653.7 images/s, compared
with 2,389.6 images/s for the immediately preceding native-bitmap path (+11.1%). Aggregate decode
CPU fell from 5,334.4 ms to 4,464.9 ms (-16.3%); managed allocation changed from 339,147 to
341,635 bytes/image (+0.7%). The Windows pool retains at most four arrays per size bucket, reducing
retained capacity versus the global shared pool. Every run retained checksum
`4862054`. Reports are `decode-privatepool4-1.json` through `decode-privatepool4-5.json`.

Five isolated Windows x64 runs on the same 3,670-image dataset reduced average aggregate decode
CPU from 5,276.9 to 5,067.3 ms (4.0%) and average allocation from 423,857 to 338,830 bytes/image
(20.1%). Average peak process working set fell from 402.4 to 395.2 MiB. Every report retained
checksum `4862054`. The candidate's total throughput was lower in that contaminated comparison
window because resize aggregate time rose; the reports should therefore be used as decode and
allocation evidence rather than as a whole-pipeline throughput claim. They are stored as
`artifacts/image-benchmark/decode-zero-copy-stream-hybrid-*.json`.

Pixel parity was checked by comparing the optimized backend with the previous Skia copy/bitmap
route for 11 JPEG/PNG fixtures and RGB24, BGR24, RGBA32, BGRA32 and Gray8 targets. Seekable stream
position, non-seekable input, stream ownership and encoded-size limits were also exercised.

The same build was validated on Ubuntu x64 and the AMD Ryzen 7 8745H host with three isolated
model-input runs. Average aggregate decode CPU fell from 5,791.8 to 5,665.6 ms (2.2%) and
allocation fell from 344,700 to 340,891 bytes/image (1.1%), with checksum `4862054` unchanged.
The 2,104.7 images/s total average is not attributed to the decode change because resize and tensor
stage timings also improved under the new host conditions. Reports are stored as
`artifacts/image-benchmark/decode-linux-current-*.json`.

The final Linux native-buffer build was retested after the `ref readonly` resize and grayscale SIMD
changes. Three isolated runs averaged 2,177.6 images/s and 5,261.8 ms aggregate decode CPU, a 7.1%
decode reduction and 3.5% throughput increase versus the prior Linux current build. Managed
allocation remained effectively flat at 341,747 bytes/image (+0.3%), and checksum `4862054` was
unchanged. Reports are `decode-final-linux-1.json` through `decode-final-linux-3.json`.

## Linux x64 standalone resize baseline

Three isolated-process repeats used Ubuntu 26.04 on an AMD Ryzen 7 8745H (16 logical processors),
.NET 10.0.3 and DOP 8. The input was the same 3,670-image TensorFlow `flower_photos` dataset and the
production-style `file` + `model-input` pipeline.

- Cached separable RGB/BGR resize: 1,907.6 to 1,996.0 images/s, 1,965.6 images/s average.
- All hardware intrinsics disabled: 957.5 to 966.7 images/s, 963.5 images/s average.
- Cached-path allocation: 344,700 bytes/image on average; average peak working set is 410.8 MiB.
- Average aggregate resize CPU is 6,923.8 ms, 47.2% of decode + resize + tensor stage CPU; decode and
  tensor conversion account for 39.5% and 13.4%.
- The cached path improves throughput 26.0% versus the previous 1,560.0 images/s adaptive scalar
  resize route and reduces aggregate resize CPU 35.5% from 10,736 ms.

The earlier CPU-specific measurements showed that AVX2 gather resize was slower than scalar resize
on the AMD host. Current production keeps the cached separable RGB/BGR path on Intel and AMD, but
selects scalar vertical merge on AMD because measured AVX2 conversion/packing was slower there.
Tensor conversion remains SIMD-accelerated independently. Current optimized reports are
`artifacts/image-benchmark/linux-amd-rgb-cached-*.json`; older gather and scalar reports remain in
`linux-amd-avx2-scalar-resize-*.json`, `linux-amd-avx2-*.json` and `linux-amd-scalar-*.json` for
baseline comparison.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Image.Benchmarks -c Release -- `
  --dataset artifacts/image-benchmark/datasets/tensorflow-flowers/flower_photos `
  /tmp/result.json 8 file model-input
```
