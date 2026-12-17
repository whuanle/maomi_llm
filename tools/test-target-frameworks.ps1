#Requires -Version 7.0
param()
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$run = [guid]::NewGuid().ToString('N')
$root = Join-Path $repo "artifacts/frameworks/$run"
$feed = Join-Path $root 'feed'
$baseVersion = ([xml](Get-Content -Raw -LiteralPath (Join-Path $repo 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText.Split('-')[0]
$version = "$baseVersion-alpha.local.g$run"
function Invoke-CheckedDotnet {
    & dotnet @args
    if ($LASTEXITCODE -ne 0) { throw "dotnet $args failed ($LASTEXITCODE)" }
}

Push-Location $repo
try {
    & ./tools/pack-runtime-modules.ps1 -OutputPath $feed -Version $version
    $packages = @(Get-Content (Join-Path $feed 'manifest.json') -Raw | ConvertFrom-Json)
    $projects = @(Get-ChildItem src/*/*.csproj -File | Where-Object {
        ([xml](Get-Content -Raw -LiteralPath $_.FullName)).Project.PropertyGroup.IsPackable -contains 'true'
    } | ForEach-Object BaseName)
    foreach ($name in $projects) {
        if ($name -cnotmatch '^Maomi\.LLM\..+') { throw "Invalid package project name: $name" }
    }
    if (Compare-Object $projects $packages.id -CaseSensitive) { throw 'Package list does not match the runtime projects.' }

    # Exercise only public NuGet assets, without inheriting the repository's build props or targets.
    $consumer = Join-Path $root 'consumer'
    New-Item -ItemType Directory -Path $consumer | Out-Null
    '<Project />' | Set-Content (Join-Path $consumer 'Directory.Build.props')
    '<Project />' | Set-Content (Join-Path $consumer 'Directory.Build.targets')
    $frameworks = @('net11.0', 'net10.0', 'net9.0', 'net8.0')
    $references = foreach ($id in $projects) {
        "    <PackageReference Include=""$id"" Version=""[$version]"" />"
    }
    $project = Join-Path $consumer 'Consumer.csproj'
    @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFrameworks>$($frameworks -join ';')</TargetFrameworks>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>
  <ItemGroup>
$($references -join [Environment]::NewLine)
  </ItemGroup>
</Project>
"@ | Set-Content $project
    @'
using System;
using System.Linq;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;

var loader = new ModelLoader(adapters: new ModelAdapterRegistry(JevRuntime.Adapter));
using var model = loader.Load(args[0]);
using var session = model.CreateJevSession();
var result = session.Run(new sbyte[16], "");
if (Environment.Version.Major != int.Parse(args[1]) ||
    !result.Logits.SequenceEqual(new sbyte[] { 0, -1, 0, 0 }) ||
    !result.Scores.SequenceEqual(new byte[] { 128, 114, 128, 128 }))
    throw new InvalidOperationException("Unexpected runtime or JEV result.");
Console.WriteLine($"JEV package inference passed on .NET {Environment.Version}");
'@ | Set-Content (Join-Path $consumer 'Program.cs')
    Invoke-CheckedDotnet build $project -c Release "-p:RestoreAdditionalProjectSources=$feed"

    foreach ($tfm in $frameworks) {
        $output = Join-Path $consumer "bin/Release/$tfm"
        foreach ($package in $packages) {
            $name = "$($package.id).dll"
            $zip = [IO.Compression.ZipFile]::OpenRead((Join-Path $feed $package.file))
            try {
                $stream = $zip.GetEntry("lib/$tfm/$name").Open()
                try { $expected = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
                if ((Get-FileHash -LiteralPath (Join-Path $output $name)).Hash -ne $expected) {
                    throw "Wrong binary for $name on $tfm"
                }
            } finally { $zip.Dispose() }
        }
        Invoke-CheckedDotnet (Join-Path $output 'Consumer.dll') tests/fixtures/jev/maomi-jev-reference.gguf ($tfm.Substring(3).Split('.')[0])
        # Keep compatibility restores separate from the default solution's obj and bin.
        $build = Join-Path $root $tfm
        $override = @()
        if ($tfm -ne 'net11.0') { $override += "-p:MaomiAppFramework=$tfm" }
        foreach ($path in 'tests/Maomi.LLM.CoreOnly.Tests', 'tests/Maomi.LLM.Runtime.Tests', 'src/Maomi.LLM.Cli') {
            $name = Split-Path $path -Leaf
            Invoke-CheckedDotnet build $path -c Release --artifacts-path $build @override
            $outputDir = Join-Path $build "bin/$name/release"
            $config = Get-Content (Join-Path $outputDir "$name.runtimeconfig.json") -Raw | ConvertFrom-Json
            if ($config.runtimeOptions.tfm -ne $tfm) { throw "Expected $name to target $tfm" }
            $exe = Join-Path $outputDir "$name.dll"
            switch ($name) {
                'Maomi.LLM.CoreOnly.Tests' { Invoke-CheckedDotnet $exe --fixtures tests/fixtures }
                'Maomi.LLM.Runtime.Tests' { Invoke-CheckedDotnet $exe --suite all --fixtures tests/fixtures }
                'Maomi.LLM.Cli' {
                    & pwsh -NoProfile -File tests/Maomi.LLM.Cli.Tests.ps1 -CliPath $exe
                    if ($LASTEXITCODE -ne 0) { throw "CLI tests failed on $tfm" }
                }
            }
        }
    }
    Write-Output "Verified $($packages.Count) packages on $frameworks"
} finally { Pop-Location }
