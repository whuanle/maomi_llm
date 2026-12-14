# Run in PowerShell 7 at the checkout root on the same Windows machine as run.ps1.
param(
    [Parameter(Mandatory)][string]$Before,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$SimdRoot
)
$ErrorActionPreference = 'Stop'
$name = 'Maomi.LLM.ModelScaling.Benchmarks'
$demo = 'Maomi.LLM.Ocr.Demo'
$old = (Resolve-Path "$Before/build/bin/$name/release").Path
$oldDemo = (Resolve-Path "$Before/build/bin/$demo/release/$demo.exe").Path
$inventory = Import-Csv "$Before/survey.csv" | Where-Object lanes -eq 1
if ($inventory.Count -ne 30) { throw "Expected the original 30 non-OCR configurations." }
if (Test-Path $Output) { throw "Choose a new output directory." }
$root = (New-Item -Type Directory $Output).FullName
$settings = @{DOTNET_PROCESSOR_COUNT='4'; DOTNET_TieredCompilation='0'; TRANSLATION_CPU_MASK='1360'
              MAOMI_SURVEY_LONG='0'; MAOMI_SURVEY_WARM_ALL='0'}
$previous = @{}
$process = [Diagnostics.Process]::GetCurrentProcess()
$mask = $process.ProcessorAffinity
function Invoke-ScalingRun([string]$Directory, [string]$FileName, [string[]]$Options) {
    & "$Directory/$name.exe" $Models @Options > "$root/$FileName.csv"
    if ($LASTEXITCODE) { throw "Benchmark failed for $FileName" }
}
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    foreach ($project in $name,$demo) {
        dotnet build "$PSScriptRoot/../$project" -c Release --artifacts-path "$root/build" -p:NuGetAudit=false -v:q -m:4
        if ($LASTEXITCODE) { throw "Build failed for $project" }
    }
    $new = "$root/build/bin/$name/release"
    Invoke-ScalingRun $new 'final' @('--survey')
    Invoke-ScalingRun $new 'final-scale' @()
    $targets = $inventory | Where-Object { [int]$_.generated -gt 0 } | ForEach-Object {
        if ($_.profile -eq 'IndexTranslate') { 'IndexTranslate-pool4' } else { "$($_.profile)-reuse" }
    }
    $env:MAOMI_SURVEY_WARM_ALL = '1'
    Invoke-ScalingRun $new 'retained' (@('--survey') + $targets)
    $env:MAOMI_SURVEY_WARM_ALL = '0'
    # Same driver and repeated input for both builds. Only copy into the fresh output.
    $copy = (New-Item -Type Directory "$root/long-before").FullName
    Copy-Item "$old/*" $copy
    Copy-Item "$new/$name.dll" $copy -Force
    $targets = $inventory | Where-Object { [int]$_.generated -eq 0 -and $_.profile -ne 'jev-event' } | ForEach-Object profile
    $env:MAOMI_SURVEY_LONG = '1'
    Invoke-ScalingRun $copy 'long-before' (@('--survey') + $targets)
    Invoke-ScalingRun $new 'long-after' (@('--survey') + $targets)
    $env:MAOMI_SURVEY_LONG = '0'
    $small = ($inventory | Where-Object { $_.generated -eq '7' -and $_.profile -ne 'm2m100-418m' }).profile
    $repeat = @('--survey','Plamo',$small,'jevembed-kalm-mini','marian-f32','marian-f16','minilm-f32')
    Invoke-ScalingRun $old 'repeat-old-1' $repeat
    Invoke-ScalingRun $new 'repeat-new-1' $repeat
    Invoke-ScalingRun $new 'repeat-new-2' $repeat
    Invoke-ScalingRun $old 'repeat-old-2' $repeat
    Invoke-ScalingRun $new 'scale-check-new' @()
    Invoke-ScalingRun $old 'scale-check-old' @()
    $page = @('oxr',"$Models/oxr-1.0/model.safetensors",'tests/fixtures/real-models/ocr','auto','1','1')
    $process.ProcessorAffinity = 256
    & $oldDemo @page "$root/oxr-before.json"
    if ($LASTEXITCODE) { throw 'Old page recognition failed' }
    foreach ($threads in 1,4) {
        $process.ProcessorAffinity = if ($threads -eq 4) { 1360 } else { 256 }
        & "$root/build/bin/$demo/release/$demo.exe" @page "$root/oxr-$threads.json" $threads
        if ($LASTEXITCODE) { throw "Page recognition failed at $threads" }
    }
    $process.ProcessorAffinity = $mask
    & "$PSScriptRoot/ocr.ps1" -BorrowComparison -Output "$root/ocr" -Models $Models -Measurements $Measurements -V5 $V5 -V6 $V6 -SimdRoot $SimdRoot
    python "$PSScriptRoot/compare_native.py" $Before $root "$root/results"
    if ($LASTEXITCODE) { throw 'Comparison failed' }
} finally {
    $process.ProcessorAffinity = $mask
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
}
