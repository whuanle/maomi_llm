param([string[]]$Versions = @('math','both'),[string]$ModelRoot='G:/models/maomi-bench',[string]$Data='G:/embed-lab')
$ErrorActionPreference='Stop'
$affinity = [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity
$before = @{}
foreach ($key in @('DOTNET_EnableHWIntrinsic','DOTNET_TieredCompilation','DOTNET_PROCESSOR_COUNT')) {
    $before[$key] = [Environment]::GetEnvironmentVariable($key)
}
try {
    $env:DOTNET_PROCESSOR_COUNT='1'
    $env:DOTNET_TieredCompilation='0'
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=0x400
    $root=Resolve-Path "$PSScriptRoot/../../.."
    $work="$root/artifacts/r5"
    $name='Maomi.LLM.JevEmbed.Tests'
    dotnet build "$root/tests/$name" -p:UseSharedCompilation=false -p:NuGetAudit=false -c Release --artifacts-path "$work/obj-test" -o "$work/test"
    if ($LASTEXITCODE) {throw 'Test build failed'}
    foreach ($v in $Versions) {
        Copy-Item "$work/$v/*.dll" -Destination "$work/test" -Force
        foreach ($suite in @('documents','long')) {
            $extra=@()
            if ($suite -eq 'long') { $extra = @('--case','boundary1024') }
            dotnet "$work/test/$name.dll" --suite $suite --mode packed --model-root $ModelRoot --data $Data @extra --json "$work/$v-$suite.json"
            if ($LASTEXITCODE) { throw "Regression failed for $v $suite" }
        }
    }
}
finally {
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = $affinity
    foreach ($key in $before.Keys) { [Environment]::SetEnvironmentVariable($key,$before[$key]) }
}
