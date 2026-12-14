param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$OnnxPairs
)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath($OutputPath)
$SimdRoot = (Resolve-Path $SimdRoot).Path
$p = 'Maomi.LLM.Ocr.CpuComparison'
if (Test-Path $dir) { throw 'Choose a fresh output directory' }
$flags = @()
if ($OnnxPairs) { $flags += '--onnx' }
python "$PSScriptRoot/profile_nodes.py" $SimdRoot "$dir/src" @flags
if ($LASTEXITCODE) { throw 'Pinned node instrumentation failed' }
dotnet build "$PSScriptRoot/$p.csproj" -c Release --artifacts-path "$dir/build" "-p:SimdRoot=$SimdRoot" -p:NuGetAudit=false -v:q "-p:CustomAfterMicrosoftCommonTargets=$dir/src/profile.targets"
if ($LASTEXITCODE) { throw 'Probe build failed' }
$app = "$dir/build/bin/$p/release/$p.exe"
$settings = @{ DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; SIMD_OCR_BACKEND='cpu'; OCR_DIAG='0'; MAOMI_DEDICATED='0'; MAOMI_FP32='1'; OCR_NODE_TSV='' }
$saved = @{}
try {
    foreach ($key in $settings.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    $maomi = if ($OnnxPairs) { 'onnx' } else { 'maomi' }
    foreach ($v in 'v5','v6') {
        $model = if ($v -eq 'v5') { $V5 } else { $V6 }
        $dictionary = if ($v -eq 'v5') { "$Measurements/dict.txt" } else { "$SimdRoot/models/ppocr_keys.txt" }
        foreach ($i in 1..4) {
            $order = if ($i % 2) { 'simd',$maomi } else { $maomi,'simd' }
            foreach ($engine in $order) {
                $prefix = "$dir/$v-$engine-$i"
                $env:OCR_NODE_TSV = "$prefix.tsv"
                & $app $engine 1 6 8 4 "$prefix.json" $v $model $dictionary "$Measurements/data"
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
