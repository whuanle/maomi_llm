# Tiny FP32 detector consumer

The executable accepts one path to the pinned detection ONNX image. Both build modes depend only on the new detector project or package. Its transitive Runtime.Onnx dependency supplies the independent LoadOnnx entry point. The test uses public APIs without reflection.

Each 640 × 640 score map is compared bit for bit against the generic loader with FP32 accumulation enabled. The inputs exercise random values, sparse impulses, repeating columns and the lower-right edge. The single-permit run checks queued cancellation and session recovery. A two-permit run starts distinct requests against the same model through a barrier and keeps the sessions alive after closing the model. The consumer also checks rejection of a same-size model with a modified byte, session limits and release of all reservations.

From the repository root in PowerShell, run the source or NativeAOT build.

```powershell
$name = 'Maomi.LLM.Ocr.PpOcrV6.Tiny.Det.Fp32.Consumer'
$project = "tests/$name"
$model = 'artifacts/ocr-cpu/models/det.onnx'
dotnet run --project $project -c Release -- $model
dotnet publish $project -c Release -f net11.0 -r win-x64 -p:PublishAot=true -o artifacts/tiny-det-aot
& "artifacts/tiny-det-aot/$name.exe" $model
```

For the package mode set `$feed` and `$version` to a local feed and exact version containing Runtime, Runtime.Onnx and the Tiny detector. The following commands also exercise the JIT fallback in a fresh process. Without FP32 FMA, the consumer limits inference to a single pair of random score maps and retains the load, cancellation and cleanup checks.

```powershell
$output = Join-Path $PWD 'artifacts/tiny-det-package'
dotnet build $project -c Release -p:UseOcrPackages=true -p:MaomiPackageVersion=$version `
    -p:ArtifactsPath=$output -p:RestorePackagesPath="$output/packages" `
    -p:RestoreAdditionalProjectSources=$feed
$consumer = "$output/bin/$name/release/$name.dll"
dotnet $consumer $model
$previous = $env:DOTNET_EnableHWIntrinsic
try {
    $env:DOTNET_EnableHWIntrinsic = '0'
    dotnet $consumer $model
} finally {
    $env:DOTNET_EnableHWIntrinsic = $previous
}
```
