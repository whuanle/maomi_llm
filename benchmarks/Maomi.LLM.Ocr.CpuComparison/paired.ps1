param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$OutputPath
)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath($OutputPath)
$p = 'Maomi.LLM.Ocr.CpuComparison'
$app = "$Measurements/build/bin/$p/release/$p.exe"
if (!(Test-Path $app)) { throw 'Run run.ps1 -Fp32 first' }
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
            $dictionary = if ($v -eq 'v5') { "$Measurements/dict.txt" } else { "$SimdRoot/models/ppocr_keys.txt" }
            foreach ($lanes in 1,4) {
                $env:MAOMI_DEDICATED = if ($lanes -eq 4) { '1' } else { '0' }
                foreach ($engine in $order) {
                    $file = "$dir/$v-$lanes-$engine-$i.json"
                    & $app $engine $lanes 176 1 4 $file $v $model $dictionary "$Measurements/data"
                    if ($LASTEXITCODE) { throw "Failed $file" }
                }
            }
        }
    }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key,$saved[$key]) }
}
