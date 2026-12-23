$ErrorActionPreference = "Stop"
$root = "artifacts/ocr-cpu"
$before = (Get-Process -Id $PID).ProcessorAffinity
$settings = @{}
foreach ($key in 'DOTNET_PROCESSOR_COUNT','DOTNET_ReadyToRun','DOTNET_TieredCompilation','DOTNET_JitDisasm','DOTNET_JitStdOutFile') {
    $settings[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    (Get-Process -Id $PID).ProcessorAffinity = 1365
    dotnet build benchmarks/OcrCpu/Probe -c Release -p:NuGetAudit=false -o "$root/probe"
    if ($LASTEXITCODE -ne 0) {throw "Build failed"}
    (Get-Process -Id $PID).ProcessorAffinity = 4
    $env:DOTNET_PROCESSOR_COUNT = "1"
    $env:DOTNET_ReadyToRun = "0"
    $env:DOTNET_TieredCompilation = "0"
    $env:DOTNET_JitDisasm = "*Accumulate*"
    $env:DOTNET_JitStdOutFile = "$root/register.asm"
    dotnet "$root/probe/Probe.dll" > "$root/probe.csv"
    if ($LASTEXITCODE -ne 0) {throw "Probe failed"}
} finally {
    (Get-Process -Id $PID).ProcessorAffinity = $before
    foreach ($key in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
}
