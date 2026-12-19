# Run at repository root. Only Maomi's GGUF recognition sessions are invoked.
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$SimdRoot,
    [string]$SimdReferenceDir,
    [switch]$BorrowComparison
)
$ErrorActionPreference = 'Stop'
if (Test-Path $Output) { throw 'Choose a fresh output directory.' }
function Assert-Input([string]$Path, [string]$Hash) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Hash) { throw "Unexpected asset $Path" }
}
Assert-Input "$Measurements/data/rows.tsv" '99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeB5a96fe1b'
Assert-Input "$Measurements/dict.txt" 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'
Assert-Input "$Measurements/dict-v6.txt" '2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc'
Assert-Input "$V5/model-f32.gguf" '48d77c63ba70617f9f51aa693de53df5a7067be2fdef712ba7131c6737a09a1c'
Assert-Input "$V6/model-f32.gguf" 'b6e3f78219bc2c20b4038542b2b43411038fb990f3d0d3f26a3d214d4ab9a055'
$profiles = [ordered]@{
    'v3-en' = "$Models/pp-ocrv3-rec-en"
    'v3-zh' = "$Models/pp-ocrv3-rec-zh"
    'v4' = "$Models/_engine-baseline/pp-ocrv4"
    'v5' = $V5
    'v6' = $V6
}
function Get-BenchmarkDictionary([string]$Key) {
    if ($Key -eq 'v5') { return "$Measurements/dict.txt" }
    if ($Key -eq 'v6') { return "$Measurements/dict-v6.txt" }
    return 'unused'
}
$bench = 'Maomi.LLM.Ocr.CpuComparison'
$simd = (Resolve-Path $SimdRoot).Path
. "$PSScriptRoot/../$bench/Invoke-OcrBenchmark.ps1"
. "$PSScriptRoot/../$bench/Assert-SimdProvenance.ps1"
$simdProvenance = Assert-SimdProvenance -SimdRoot $simd -SimdReferenceDir $SimdReferenceDir
$reference = if ($SimdReferenceDir) { "-p:SimdReferenceDir=$((Resolve-Path $SimdReferenceDir).Path)" } else { $null }
dotnet build "$PSScriptRoot/../$bench" -c Release --artifacts-path "$Output/build" "-p:SimdRoot=$simd" $reference -p:NuGetAudit=false -v:q -m:4
if ($LASTEXITCODE) { throw 'OCR build failed' }
$app = "$Output/build/bin/$bench/release/$bench.exe"
Assert-SimdProvenance -SimdRoot $simd -SimdReferenceDir $SimdReferenceDir `
    -BuiltOutputDir (Split-Path $app -Parent) | Out-Null
$simdProvenance | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$Output/simd-provenance.json" -Encoding utf8
$previous = @{}
$settings = @{DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; MAOMI_FP32='1'; MAOMI_DEDICATED='0'; MAOMI_BORROW='0'; OCR_DIAG='0'}
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    if ($BorrowComparison) {
        foreach ($trial in 1..3) {
            $modes = if ($trial -eq 2) { 'borrow','task' } else { 'task','borrow' }
            foreach ($key in $profiles.Keys) {
                foreach ($lanes in 1,4) {
                    $env:DOTNET_PROCESSOR_COUNT = "$lanes"
                    foreach ($mode in $modes) {
                        $env:MAOMI_DEDICATED = [int]($lanes -eq 4 -and $mode -eq 'task')
                        $env:MAOMI_BORROW = [int]($mode -eq 'borrow')
                        $file = "$Output/$key-$mode-$lanes-$trial.json"
                        Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
                            'maomi', $lanes, 176, 1, 4, $file, $key, $profiles[$key], (Get-BenchmarkDictionary $key), "$Measurements/data"
                        )
                        if ($LASTEXITCODE) { throw "Failed $file" }
                    }
                }
            }
        }
        return
    }
    foreach ($trial in 1..6) {
        foreach ($key in $profiles.Keys) {
            if ($trial -gt 2 -and $key -notin 'v5','v6') { continue }
            foreach ($lanes in 1,4) {
                $env:DOTNET_PROCESSOR_COUNT = "$lanes"
                $env:MAOMI_DEDICATED = [int]($lanes -eq 4)
                $file = "$Output/$key-$lanes-$trial.json"
                Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
                    'maomi', $lanes, 176, 1, 4, $file, $key, $profiles[$key], (Get-BenchmarkDictionary $key), "$Measurements/data"
                )
                if ($LASTEXITCODE) { throw "Failed $file" }
            }
        }
    }
    # Repeat V4 because of the spread in the initial two trials. Preserve all samples.
    foreach ($trial in 3,4) {
        foreach ($lanes in 1,4) {
            $env:DOTNET_PROCESSOR_COUNT = "$lanes"
            $env:MAOMI_DEDICATED = [int]($lanes -eq 4)
            $file = "$Output/v4-$lanes-$trial.json"
            Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
                'maomi', $lanes, 176, 1, 4, $file, 'v4', $profiles['v4'], (Get-BenchmarkDictionary 'v4'), "$Measurements/data"
            )
            if ($LASTEXITCODE) { throw 'V4 repeat failed' }
        }
    }
    $env:MAOMI_FP32 = '0'
    $env:MAOMI_DEDICATED = '0'
    foreach ($trial in 1,2) {
        foreach ($key in 'v5','v6') {
            $env:DOTNET_PROCESSOR_COUNT = '1'
            $file = "$Output/$key-strict-$trial.json"
            Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
                'maomi', 1, 176, 1, 4, $file, $key, $profiles[$key], (Get-BenchmarkDictionary $key), "$Measurements/data"
            )
            if ($LASTEXITCODE) { throw 'Strict comparison failed' }
        }
    }
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
}
