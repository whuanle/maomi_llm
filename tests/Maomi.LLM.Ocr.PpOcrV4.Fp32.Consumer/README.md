# PP-OCRv4 FP32 consumer checks

From the repository root, use the original frozen GGUF and checked-in raw pixels. The source build compares text, character IDs, per-character probabilities and mean confidence against the existing `PpOcrV4Runtime.LoadFp32` entry point. The package build references only `Maomi.LLM.Runtime.Ocr.PpOcrV4.Fp32` and compares its two public loading paths. Both builds check cancellation, session retention after model closure, budget release and 12 Gray8/RGB24 inputs.

```powershell
$project = 'tests/Maomi.LLM.Ocr.PpOcrV4.Fp32.Consumer'
$model = 'artifacts/models/gguf/rec-f32.gguf'
$fixtures = 'tests/fixtures/real-models/ocr'
dotnet run --project $project -c Release -- $model $fixtures
```

Use an isolated package cache and a freshly packed local feed containing Runtime, Runtime.Ocr, Runtime.Ocr.PaddleCtc and Runtime.Ocr.PpOcrV4.Fp32. Supply the feed path and its exact version in `$feed` and `$version`. The SDK packs must be available from configured sources.

```powershell
$output = Join-Path $PWD 'artifacts/pp4-package-check'
dotnet build $project -c Release -p:UseOcrPackages=true -p:MaomiPackageVersion=$version `
    -p:ArtifactsPath=$output -p:RestorePackagesPath="$output/packages" `
    -p:RestoreAdditionalProjectSources=$feed
$consumer = "$output/bin/Maomi.LLM.Ocr.PpOcrV4.Fp32.Consumer/release/Maomi.LLM.Ocr.PpOcrV4.Fp32.Consumer.dll"
dotnet $consumer $model $fixtures
```

To check the portable path, launch the same consumer in a fresh process with `DOTNET_EnableHWIntrinsic=0`. Check that its output reports `FP32 FMA=False`. Run source and package checks separately from performance measurements.

On FP32 FMA hardware, source builds also compare randomized unaligned inputs against the original kernels. These checks cover all five depthwise geometries, both sequence widths in channels, the pooling layout, and all 265,000 logits including the last classifier column.
