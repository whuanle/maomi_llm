param(
    [string]$OutputRoot = ('artifacts/jevos-package-' + [guid]::NewGuid().ToString('N')),
    [string]$Feed,
    [string]$PlatformFeed,
    [string]$Version,
    [string]$Reference,
    [switch]$JevOsQ4,
    [switch]$PublishAot
)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if (!$Version) {
    $Version = ([xml](Get-Content -Raw -LiteralPath (Join-Path $repo 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText
    if (!$Version) { throw 'MaomiPackageVersion is missing.' }
}
$root = [IO.Path]::GetFullPath((Join-Path $repo $OutputRoot))
$allowed = [IO.Path]::GetFullPath((Join-Path $repo 'artifacts')) + [IO.Path]::DirectorySeparatorChar
if (-not $root.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)) { throw 'Consumer output must stay in workspace artifacts.' }
if (Test-Path -LiteralPath $root) { throw 'Choose a fresh output/cache directory.' }
New-Item -ItemType Directory -Path $root | Out-Null
function Checked([scriptblock]$Action) { & $Action; if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
Push-Location $repo
try {
    $module = if ($JevOsQ4) { 'Maomi.LLM.Runtime.Jev.JevOS.Q4' } else { 'Maomi.LLM.Runtime.Jev.JevOS' }
    $probeArgs = @()
    if ($Reference) {
        $file = if ($JevOsQ4) { 'jevos-v4-q4_k_m.gguf' } else { 'jevos-v4-q8_0.gguf' }
        $probeArgs = @("G:/models/maomi-bench/jevos-v4/$file", $Reference)
    }
    if (-not $Feed) {
        $Feed = Join-Path $root 'feed'
        & (Join-Path $repo 'tools/pack-runtime-modules.ps1') -OutputPath $Feed -Version $Version -ModuleIds $module
    }
    $Feed = [IO.Path]::GetFullPath($Feed)
    $escaped = [Security.SecurityElement]::Escape($Feed)
    $config = Join-Path $root 'NuGet.Config'
    $platform = if ($PlatformFeed) { [Security.SecurityElement]::Escape([IO.Path]::GetFullPath($PlatformFeed)) } else { 'https://api.nuget.org/v3/index.json' }
    [IO.File]::WriteAllText($config, '<configuration><packageSources><clear/><add key="local" value="'+$escaped+'"/><add key="platform" value="'+$platform+'"/></packageSources><packageSourceMapping><packageSource key="local"><package pattern="Maomi.LLM.*"/></packageSource><packageSource key="platform"><package pattern="Microsoft.*"/><package pattern="System.*"/><package pattern="runtime.*"/></packageSource></packageSourceMapping></configuration>')
    $project = 'tests/Maomi.LLM.JevOS.Inference.PackageConsumer'
    $cache = Join-Path $root 'fresh-nuget'
    Checked { dotnet build $project -c Release --artifacts-path (Join-Path $root 'jit-build') --configfile $config --packages $cache -p:MaomiPackageVersion=$Version -p:JevOsQ4=$JevOsQ4 -p:NuGetAudit=false }
    $dll = Join-Path $root 'jit-build/bin/Maomi.LLM.JevOS.Inference.PackageConsumer/release/Maomi.LLM.JevOS.Inference.PackageConsumer.dll'
    Checked { dotnet $dll @probeArgs }
    if ($PublishAot) {
        Checked { dotnet publish $project -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=avx2 --artifacts-path (Join-Path $root 'aot-build') -o (Join-Path $root 'aot') --configfile $config --packages $cache -p:MaomiPackageVersion=$Version -p:JevOsQ4=$JevOsQ4 -p:NuGetAudit=false }
        Checked { & (Join-Path $root 'aot/Maomi.LLM.JevOS.Inference.PackageConsumer.exe') @probeArgs }
    }
    Get-ChildItem -LiteralPath (Split-Path $dll -Parent) -Filter 'Maomi.LLM.*.dll' -File | Get-FileHash -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json | Set-Content (Join-Path $root 'loaded-dlls.json')
    Write-Output "PASS package-only JevOS inference consumer: $root"
} finally { Pop-Location }
