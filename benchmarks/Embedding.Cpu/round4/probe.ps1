param([string[]]$Versions = @('base','tile','align','reuse'))
$ErrorActionPreference = 'Stop'
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x100
$work = Join-Path $PSScriptRoot '../../../artifacts/r4'
dotnet build "$PSScriptRoot/Probe.csproj" -p:UseSharedCompilation=false -p:NuGetAudit=false -c Release --artifacts-path "$work/obj-probe" -o "$work/probe"
if ($LASTEXITCODE) { throw 'Probe build failed' }
foreach ($v in $Versions) {
    Copy-Item "$work/$v/Maomi.LLM.Runtime.Embedding.JevEmbed.dll" -Destination "$work/probe" -Force
    dotnet "$work/probe/Maomi.LLM.JevEmbed.Tests.dll" "$work/$v-micro.csv"
    if ($LASTEXITCODE) { throw "Probe failed for $v" }
}
