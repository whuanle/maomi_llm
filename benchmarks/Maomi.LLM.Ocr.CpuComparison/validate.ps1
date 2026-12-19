param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$CorpusDir,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$MultiAssets,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$Previous
)

# Run from the repository root. Keep test builds, timings and offline oracles separate.
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path $root) { throw "Use a new output directory: $root" }
$v6Folder = (Resolve-Path $V6).Path
$v6Assets = Split-Path -Parent $v6Folder
$assets = (Resolve-Path $MultiAssets).Path
New-Item -ItemType Directory -Path $root | Out-Null

function Invoke-ValidationCommand([string]$name, [string]$program, [string[]]$parameters) {
    $log = Join-Path $root "$name.log"
    & $program @parameters *> $log
    $code = $LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 4
    if ($code -ne 0) { throw "$name failed. See $log" }
}

$consumer = 'Maomi.LLM.Ocr.MultiModel.PublicConsumer'
foreach ($project in 'Maomi.LLM.Runtime.Tests', 'Maomi.LLM.CoreOnly.Tests', $consumer) {
    Invoke-ValidationCommand "build-$project" dotnet @('build', "tests/$project", '-c', 'Release',
        '--artifacts-path', "$root/tests", '-p:NuGetAudit=false', '-v:q')
    $app = "$root/tests/bin/$project/release/$project.exe"
    if ($project -ne $consumer) {
        Invoke-ValidationCommand $project $app @('--suite','all','--fixtures','tests/fixtures')
    }
}

$saved = @{}
foreach ($key in 'MAOMI_FP32','MAOMI_DISABLE_FMA','DOTNET_EnableAVX2') {
    $saved[$key] = [Environment]::GetEnvironmentVariable($key)
}
try {
    $env:MAOMI_FP32 = '1'
    foreach ($mode in 'fp32','no-fma','no-avx2') {
        $env:MAOMI_DISABLE_FMA = if ($mode -eq 'no-fma') { '1' } else { '0' }
        $env:DOTNET_EnableAVX2 = if ($mode -eq 'no-avx2') { '0' } else { '1' }
        $scope = if ($mode -eq 'no-avx2') { 'smoke' } else { 'full' }
        foreach ($family in 'multi','v6') {
            $name = "$mode-$family"
            $options = @('--iterations','1','--scope',$scope,'--report',"$root/$name.json")
            if ($family -eq 'v6') {
                $options += @('--assets',$v6Assets,'--only','maomi.ppocrv6.tiny.rec.bench.f32.v1')
                $models = 1
            } else {
                $options += @('--assets',$assets)
                $models = 3
            }
            Invoke-ValidationCommand $name $app $options
            $cases = if ($scope -eq 'full') { 12 * $models } else { $models }
            $policy = switch ($mode) {
                'fp32' { 'Avx2 FMA=True FP32=True' }
                'no-fma' { 'Avx2 FMA=False FP32=False' }
                'no-avx2' { 'Scalar FMA=False FP32=False' }
            }
            $lines = Get-Content -LiteralPath "$root/$name.log"
            if ($lines[0] -ne "CPU kernel policy $policy" -or
                $lines[-1] -ne "PASS models=$models cases=$cases DynamicCode=True final_resources=0") {
                throw "Unexpected policy or incomplete validation in $name"
            }
        }
    }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
}

$common = @{ SimdRoot = $SimdRoot; CorpusDir = $CorpusDir; V5 = $V5; V6 = $v6Folder }
& "$PSScriptRoot/run.ps1" @common -OutputPath "$root/measurements" -Fp32
& "$PSScriptRoot/run.ps1" @common -OutputPath "$root/strict"
Invoke-ValidationCommand 'reference' python @("$PSScriptRoot/verify_quality.py",
    '--fast',"$root/measurements",'--strict',"$root/strict",'--v5',$V5,'--v6',$v6Folder)
if ($Previous) {
    foreach ($mode in 'measurements','strict') {
        Invoke-ValidationCommand "compare-$mode" python @("$PSScriptRoot/compare_runs.py",
            "$Previous/$mode","$root/$mode")
    }
}
