# Run at the repository root using the .NET 11 SDK.
$ErrorActionPreference = "Stop"
$lab = if ($env:CPU_LAB) { $env:CPU_LAB } else { "G:/community-cpu-1227" }
function Build-Runner([string]$project, [string]$output, [string[]]$flags) {
    dotnet build "benchmarks/$project" -c Release -m:4 -p:NuGetAudit=false -o "$lab/$output" @flags
    if ($LASTEXITCODE) { throw "Build failed for $project" }
}
Build-Runner "Embedding.Cpu" "embed" @("-p:Candidate=true")
Build-Runner "VisionCpu" "vision" @("-p:IsPackable=false")
Build-Runner "Translation.Cpu/Runner" "mt" @("-p:PackedM2M=true", "-p:PackedMarian=true", "-p:BatchedMarian=true", "-p:BatchedM2M=true")
Build-Runner "Translation.Cpu/Batch" "batch" @()
python -B benchmarks/OcrCpu/build.py community-1227 --kind v4net
if ($LASTEXITCODE) { throw "OCR probability runner build failed" }
