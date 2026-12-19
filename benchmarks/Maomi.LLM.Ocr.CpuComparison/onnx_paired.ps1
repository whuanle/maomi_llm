param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$SimdReferenceDir
)
$ErrorActionPreference = 'Stop'
$SimdRoot = (Resolve-Path $SimdRoot).Path
. "$PSScriptRoot/Assert-SimdProvenance.ps1"
$simdProvenance = Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir
$dir = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path $dir) { throw 'Choose a fresh output directory' }
function Assert-BenchmarkHash([string]$Path,[string]$Expected) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Expected) { throw "Unexpected file $Path" }
}
Assert-BenchmarkHash "$Measurements/data/rows.tsv" '99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeB5a96fe1b'
Assert-BenchmarkHash "$V5/original.onnx" '243a0f06d826761323e9045e9b113ab2c191c3aa50565585e628300b8eda0224'
Assert-BenchmarkHash "$V6/original.onnx" '9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6'
Assert-BenchmarkHash "$Measurements/dict.txt" 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'
Assert-BenchmarkHash "$Measurements/dict-v6.txt" '2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc'
$p = 'Maomi.LLM.Ocr.CpuComparison'
$reference = if ($SimdReferenceDir) { "-p:SimdReferenceDir=$((Resolve-Path $SimdReferenceDir).Path)" } else { $null }
dotnet build "$PSScriptRoot/$p.csproj" -c Release --artifacts-path "$dir/build" "-p:SimdRoot=$SimdRoot" $reference -p:NuGetAudit=false -v:q
if ($LASTEXITCODE) { throw 'Build failed' }
$app = "$dir/build/bin/$p/release/$p.exe"
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir `
    -BuiltOutputDir (Split-Path $app -Parent) | Out-Null
$simdProvenance | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$dir/simd-provenance.json" -Encoding utf8
. "$PSScriptRoot/Invoke-OcrBenchmark.ps1"
$settings = @{ DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; SIMD_OCR_BACKEND='cpu'; OCR_DIAG='0'; MAOMI_DEDICATED='0'; MAOMI_FP32='1' }
$saved = @{}
try {
    foreach ($key in $settings.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key,$settings[$key])
    }
    Invoke-OcrBenchmark -Application $app -ResultPath "$dir/audit.csv" -BenchmarkArguments @(
        'audit', 1, 176, 1, 4, "$dir/audit.csv", 'v5', $V5, "$Measurements/dict.txt", "$Measurements/data"
    )
    if ($LASTEXITCODE) { throw 'Preprocessing audit failed' }
    $orders = 'simd onnx aligned','aligned onnx simd','onnx aligned simd','simd aligned onnx','aligned simd onnx','onnx simd aligned'
    foreach ($i in 1..6) {
        foreach ($v in 'v5','v6') {
            $model = if ($v -eq 'v5') { $V5 } else { $V6 }
            $dictionary = if ($v -eq 'v5') { "$Measurements/dict.txt" } else { "$Measurements/dict-v6.txt" }
            foreach ($lanes in 1,4) {
                $env:DOTNET_PROCESSOR_COUNT = "$lanes"
                foreach ($engine in ($orders[$i-1] -split ' ')) {
                    $file = "$dir/$v-$lanes-$engine-$i.json"
                    Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
                        $engine, $lanes, 176, 1, 4, $file, $v, $model, $dictionary, "$Measurements/data"
                    )
                    if ($LASTEXITCODE) { throw "Failed $file" }
                }
            }
        }
    }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key,$saved[$key]) }
}
python "$PSScriptRoot/onnx_summary.py" $dir $Measurements
if ($LASTEXITCODE) { throw 'Output validation failed' }
