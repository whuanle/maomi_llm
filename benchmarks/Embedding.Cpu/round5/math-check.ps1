param([int]$Cpu = 10,[string]$Tree,[string]$Base = '1def772')
$ErrorActionPreference='Stop'
$affinity = [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity
$before = @{}
foreach ($key in @('DOTNET_EnableHWIntrinsic','DOTNET_TieredCompilation','DOTNET_PROCESSOR_COUNT')) {
    $before[$key] = [Environment]::GetEnvironmentVariable($key)
}
try {
    $env:DOTNET_PROCESSOR_COUNT='1'
    $env:DOTNET_TieredCompilation='0'
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 1 -shl $Cpu
    $root=Resolve-Path "$PSScriptRoot/../../.."
    $output = if ($Tree) { "$root/artifacts/r5/standalone" } else { "$root/artifacts/r5" }
    $work="$output/arithmetic"
    New-Item -ItemType Directory -Path $work -Force | Out-Null
    $file='src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedMath.cs'
    if (!$Tree) { $Tree = "$root/artifacts/r5/tree-math" }
    $source = git -C $root show "${Base}:$file"
    if ($LASTEXITCODE) { throw "Could not read $file from $Base" }
    $source.Replace('JevEmbedMath','OriginalMath') | Set-Content "$work/OriginalMath.cs" -Encoding utf8
    Copy-Item "$Tree/$file","$PSScriptRoot/MathCheck.cs" -Destination $work -Force
    '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFrameworks>net11.0;net10.0;net9.0;net8.0</TargetFrameworks><OutputType>Exe</OutputType></PropertyGroup></Project>' | Set-Content "$work/Check.csproj"
    dotnet build "$work/Check.csproj" -p:UseSharedCompilation=false -p:NuGetAudit=false -m:1 -c Release --artifacts-path "$output/check-obj"
    if ($LASTEXITCODE) {throw 'Arithmetic check build failed'}
    foreach ($flag in @('1','0')) {
        $env:DOTNET_EnableHWIntrinsic=$flag
        dotnet "$output/check-obj/bin/Check/release_net11.0/Check.dll" "$work/math-$flag.csv"
        if ($LASTEXITCODE) { throw "Arithmetic check failed for EnableHWIntrinsic=$flag" }
    }
}
finally {
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = $affinity
    foreach ($key in $before.Keys) { [Environment]::SetEnvironmentVariable($key,$before[$key]) }
}
