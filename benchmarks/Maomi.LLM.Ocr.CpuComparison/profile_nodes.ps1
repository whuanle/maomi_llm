param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$SimdReferenceDir,
    [string]$OnnxPairs
)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath($OutputPath)
$SimdRoot = (Resolve-Path $SimdRoot).Path
$referenceMode = -not [string]::IsNullOrWhiteSpace($SimdReferenceDir)
if ($referenceMode) { $SimdReferenceDir = (Resolve-Path $SimdReferenceDir).Path }
. "$PSScriptRoot/Assert-SimdProvenance.ps1"
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir | Out-Null
$p = 'Maomi.LLM.Ocr.CpuComparison'
if (Test-Path $dir) { throw 'Choose a fresh output directory' }
function Assert-InputHash([string]$Path, [string]$Expected) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Expected) { throw "Unexpected asset $Path" }
}
Assert-InputHash "$Measurements/data/rows.tsv" '99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeb5a96fe1b'
Assert-InputHash "$Measurements/dict.txt" 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'
Assert-InputHash "$Measurements/dict-v6.txt" '2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc'
. "$PSScriptRoot/Invoke-OcrBenchmark.ps1"
$flags = @()
if ($OnnxPairs) { $flags += '--onnx' }
if ($referenceMode) { $flags += '--maomi-only' }
python "$PSScriptRoot/profile_nodes.py" $SimdRoot "$dir/src" @flags
if ($LASTEXITCODE) { throw 'Node instrumentation failed' }
$reference = if ($referenceMode) { "-p:SimdReferenceDir=$SimdReferenceDir" } else { $null }
dotnet build "$PSScriptRoot/$p.csproj" -c Release --artifacts-path "$dir/build" "-p:SimdRoot=$SimdRoot" $reference -p:NuGetAudit=false -v:q "-p:CustomAfterMicrosoftCommonTargets=$dir/src/profile.targets"
if ($LASTEXITCODE) { throw 'Probe build failed' }
$app = "$dir/build/bin/$p/release/$p.exe"
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir `
    -BuiltOutputDir (Split-Path $app -Parent) | Out-Null
$settings = @{ DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; SIMD_OCR_BACKEND='cpu'; OCR_DIAG='0'; MAOMI_DEDICATED='0'; MAOMI_FP32='1'; MAOMI_POOLED_INPUTS='1'; OCR_NODE_TSV='' }
$saved = @{}
try {
    foreach ($key in $settings.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    $maomi = if ($OnnxPairs) { 'onnx' } else { 'maomi' }
    foreach ($v in 'v5','v6') {
        $model = if ($v -eq 'v5') { $V5 } else { $V6 }
        $dictionary = if ($v -eq 'v5') { "$Measurements/dict.txt" } else { "$Measurements/dict-v6.txt" }
        foreach ($i in 1..4) {
            $order = if ($referenceMode) {
                @($maomi)
            } elseif ($i % 2) {
                @('simd', $maomi)
            } else {
                @($maomi, 'simd')
            }
            foreach ($engine in $order) {
                $prefix = "$dir/$v-$engine-$i"
                $env:OCR_NODE_TSV = "$prefix.tsv"
                Invoke-OcrBenchmark -Application $app -ResultPath "$prefix.json" -BenchmarkArguments @(
                    $engine, 1, 6, 8, 4, "$prefix.json", $v, $model, $dictionary, "$Measurements/data"
                )
                if ($LASTEXITCODE -or !(Test-Path "$prefix.tsv")) { throw "Missing $prefix" }
            }
        }
    }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key,$saved[$key]) }
}
$baseline = if ($OnnxPairs) { $OnnxPairs } else { $Measurements }
python "$PSScriptRoot/summarize_nodes.py" $dir $baseline @flags
if ($LASTEXITCODE) { throw 'Probe validation failed' }
if ($referenceMode) {
    [ordered]@{
        schemaVersion = 1
        status = 'unsupported'
        feature = 'ocr-node-profile'
        engine = 'simd'
        mode = 'pinned-dll'
        reason = 'SimdPaddleOCR node profiling is unsupported in pinned DLL mode; pinned assemblies remain uninstrumented timing references.'
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dir 'unsupported.json') -Encoding utf8
}
