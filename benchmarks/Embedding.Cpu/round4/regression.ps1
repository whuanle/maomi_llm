param([string]$Version = 'reuse', [string]$ModelRoot = 'G:/models/maomi-bench', [string]$Data = 'G:/embed-lab')
$ErrorActionPreference = 'Stop'
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x100
$root = Resolve-Path "$PSScriptRoot/../../.."
$work = "$root/artifacts/r4"
$name = 'Maomi.LLM.JevEmbed.Tests'
dotnet build "$root/tests/$name" -p:UseSharedCompilation=false -p:NuGetAudit=false -c Release --artifacts-path "$work/obj-test" -o "$work/test"
if ($LASTEXITCODE) { throw 'Test build failed' }
Copy-Item "$work/$Version/*.dll" -Destination "$work/test" -Force
foreach ($suite in @('documents','long')) {
    $extra = @()
    if ($suite -eq 'long') { $extra = @('--case','boundary1024') }
    dotnet "$work/test/$name.dll" --suite $suite --mode packed --model-root $ModelRoot --data $Data @extra --json "$work/$suite.json"
    if ($LASTEXITCODE) { throw "Regression failed for $suite" }
}
