param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$SimdReferenceDir
)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath($OutputPath)
$p = 'Maomi.LLM.Ocr.CpuComparison'
$app = "$Measurements/build/bin/$p/release/$p.exe"
. "$PSScriptRoot/Invoke-OcrBenchmark.ps1"
. "$PSScriptRoot/Assert-SimdProvenance.ps1"
if (!(Test-Path -LiteralPath $app -PathType Leaf)) { throw 'Run run.ps1 -Fp32 first' }
function Assert-InputHash([string]$Path, [string]$Expected) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Expected) { throw "Unexpected asset $Path" }
}
Assert-InputHash "$Measurements/data/rows.tsv" '99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeb5a96fe1b'
Assert-InputHash "$Measurements/dict.txt" 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'
Assert-InputHash "$Measurements/dict-v6.txt" '2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc'
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir `
    -BuiltOutputDir (Split-Path $app -Parent) | Out-Null
New-Item -Path $dir -ItemType Directory | Out-Null
$settings = @{ DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; SIMD_OCR_BACKEND='cpu'; OCR_DIAG='0'; MAOMI_DEDICATED='0'; MAOMI_FP32='1' }
$saved = @{}
try {
    foreach ($key in $settings.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    foreach ($i in 1..4) {
        $order = if ($i % 2) { 'simd','maomi' } else { 'maomi','simd' }
        foreach ($v in 'v5','v6') {
            $model = if ($v -eq 'v5') { $V5 } else { $V6 }
            $dictionary = if ($v -eq 'v5') { "$Measurements/dict.txt" } else { "$Measurements/dict-v6.txt" }
            foreach ($lanes in 1,4) {
                $env:DOTNET_PROCESSOR_COUNT = "$lanes"
                $env:MAOMI_DEDICATED = if ($lanes -eq 4) { '1' } else { '0' }
                foreach ($engine in $order) {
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
