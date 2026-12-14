# Windows x64, from the repository root with PowerShell 7.
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Measurements,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$SimdRoot
)
$ErrorActionPreference = 'Stop'
if (Test-Path $Output) { throw 'Choose a fresh output directory.' }
$root = (New-Item -Type Directory $Output).FullName
$settings = @{DOTNET_PROCESSOR_COUNT='4'; DOTNET_TieredCompilation='0'; TRANSLATION_CPU_MASK='1360'}
$previous = @{}
$process = [Diagnostics.Process]::GetCurrentProcess()
$mask = $process.ProcessorAffinity
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    $name = 'Maomi.LLM.ModelScaling.Benchmarks'
    foreach ($project in $name,'Maomi.LLM.Ocr.Demo') {
        dotnet build "$PSScriptRoot/../$project" -c Release --artifacts-path "$root/build" -p:NuGetAudit=false -v:q -m:4
        if ($LASTEXITCODE) { throw "Build failed for $project" }
    }
    $bench = "$root/build/bin/$name/release/$name.exe"
    & $bench $Models > "$root/scale.csv"
    if ($LASTEXITCODE) { throw 'Single-request scaling failed' }
    $process.ProcessorAffinity = 256
    & "$root/build/bin/Maomi.LLM.Ocr.Demo/release/Maomi.LLM.Ocr.Demo.exe" oxr "$Models/oxr-1.0/model.safetensors" tests/fixtures/real-models/ocr auto 1 1 "$root/oxr.json"
    $process.ProcessorAffinity = $mask
    if ($LASTEXITCODE) { throw 'Page recognition failed' }
    & $bench $Models --survey > "$root/survey.csv"
    if ($LASTEXITCODE) { throw 'Session scaling failed' }
    & "$PSScriptRoot/ocr.ps1" -Output "$root/ocr" -Models $Models -Measurements $Measurements -V5 $V5 -V6 $V6 -SimdRoot $SimdRoot
    & $bench $Models --survey IndexTranslate-reuse Hunyuan-reuse > "$root/reuse.csv"
    if ($LASTEXITCODE) { throw 'State reuse failed' }
    dotnet build "$PSScriptRoot/parity.cs" -c Release -p:SelfContained=false -p:PublishAot=false -p:NuGetAudit=false -o "$root/parity" -v:q
    if ($LASTEXITCODE) { throw 'Output comparison build failed' }
    dotnet "$root/parity/parity.dll" $Models > "$root/parity.csv"
    if ($LASTEXITCODE) { throw 'Output comparison failed' }
    python -B "$PSScriptRoot/report.py" $root "$root/report"
    if ($LASTEXITCODE) { throw 'Report validation failed' }
    python -B "$PSScriptRoot/dashboard.py" "$root/report"
    if ($LASTEXITCODE) { throw 'Dashboard generation failed' }
} finally {
    $process.ProcessorAffinity = $mask
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
}
