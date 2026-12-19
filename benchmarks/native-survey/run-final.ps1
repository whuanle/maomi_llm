# Run from the repository root. Every benchmark is intentionally serialized.
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$CorpusDir,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [string]$Models = 'G:\models\maomi-bench',
    [string]$SimdReferenceDir,
    [string]$ReportOutput = 'docs/benchmarks/performance-final-2026-12-18'
)

$ErrorActionPreference = 'Stop'
$repository = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$CorpusDir = (Resolve-Path -LiteralPath $CorpusDir).Path
$benchmarkReports = (Resolve-Path (Join-Path $repository 'docs/benchmarks')).Path
$report = [IO.Path]::GetFullPath($ReportOutput)
if ([string]::IsNullOrWhiteSpace($SimdReferenceDir)) {
    $candidate = Join-Path $repository 'artifacts/bench-harness-check/bin/Maomi.LLM.Ocr.CpuComparison/release'
    if (Test-Path -LiteralPath $candidate -PathType Container) { $SimdReferenceDir = $candidate }
}
if ($SimdReferenceDir) { $SimdReferenceDir = (Resolve-Path -LiteralPath $SimdReferenceDir).Path }
$reportRelative = [IO.Path]::GetRelativePath($benchmarkReports, $report)
if ($reportRelative -eq '.' -or $reportRelative -eq '..' -or
    $reportRelative.StartsWith("..$([IO.Path]::DirectorySeparatorChar)") -or
    $reportRelative.StartsWith("..$([IO.Path]::AltDirectorySeparatorChar)")) {
    throw "ReportOutput must stay under $benchmarkReports."
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory.' }
if (Test-Path -LiteralPath $ReportOutput) { throw 'Choose a fresh report directory.' }
$root = (New-Item -ItemType Directory -Path $Output).FullName
. (Join-Path $repository 'benchmarks/Maomi.LLM.Ocr.CpuComparison/Assert-SimdProvenance.ps1')
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir | Out-Null
python -B "$PSScriptRoot/benchmark_source_identity.py" --repository $repository `
    --exclude $root --exclude $report --output "$root/source-identity-start.json"
if ($LASTEXITCODE) { throw 'Failed to capture the benchmark source identity.' }
function Invoke-Step([string]$Name, [scriptblock]$Action) {
    $started = [Diagnostics.Stopwatch]::StartNew()
    Write-Host "== $Name =="
    & $Action *>&1 | Tee-Object -FilePath (Join-Path $root "$Name.log")
    if ($LASTEXITCODE) { throw "$Name failed. See $Name.log" }
    $started.Stop()
    Write-Host ("== {0} completed in {1:F1} min ==" -f $Name,$started.Elapsed.TotalMinutes)
}

Invoke-Step coverage {
    python -B "$PSScriptRoot/coverage_inventory.py" `
        --models $Models --v5 $V5 --v6 $V6 --hash `
        --output "$root/coverage-inventory.json"
    if ($LASTEXITCODE) { throw 'Coverage inventory failed.' }
}
Invoke-Step nonocr { & "$PSScriptRoot/isolated.ps1" -Output "$root/nonocr" -Models $Models }
Invoke-Step extra { & "$PSScriptRoot/run-extra.ps1" -Output "$root/extra" -Models $Models }
Invoke-Step ocr-paired { & "$PSScriptRoot/../Maomi.LLM.Ocr.CpuComparison/run.ps1" `
    -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir -CorpusDir $CorpusDir -V5 $V5 -V6 $V6 `
    -OutputPath "$root/ocr-paired" -Fp32 }
Invoke-Step ocr-paired-4 { & "$PSScriptRoot/../Maomi.LLM.Ocr.CpuComparison/paired.ps1" `
    -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir -V5 $V5 -V6 $V6 `
    -Measurements "$root/ocr-paired" `
    -OutputPath "$root/ocr-paired/paired" }
Invoke-Step ocr-nodes { & "$PSScriptRoot/../Maomi.LLM.Ocr.CpuComparison/profile_nodes.ps1" `
    -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir -V5 $V5 -V6 $V6 `
    -Measurements "$root/ocr-paired" -OutputPath "$root/ocr-nodes" }
Invoke-Step ocr-native { & "$PSScriptRoot/ocr.ps1" -Output "$root/ocr-native" -Models $Models `
    -Measurements "$root/ocr-paired" -V5 $V5 -V6 $V6 -SimdRoot $SimdRoot `
    -SimdReferenceDir $SimdReferenceDir }
Invoke-Step onnx { & "$PSScriptRoot/../Maomi.LLM.Ocr.CpuComparison/onnx_paired.ps1" `
    -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir -V5 $V5 -V6 $V6 `
    -Measurements "$root/ocr-paired" -OutputPath "$root/onnx" }
python -B "$PSScriptRoot/benchmark_source_identity.py" --repository $repository `
    --exclude $root --exclude $report --expect "$root/source-identity-start.json" `
    --output "$root/source-identity-end.json"
if ($LASTEXITCODE) { throw 'Benchmark source identity changed while the suite was running.' }
Invoke-Step report { python -B "$PSScriptRoot/summarize-final.py" $root $report }
Write-Host "Benchmark data: $root"
Write-Host "Benchmark report: $report"
