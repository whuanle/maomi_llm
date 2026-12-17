param([string]$ArtifactsPath = (Join-Path $PSScriptRoot '../artifacts'))
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$artifacts = [IO.Path]::GetFullPath($ArtifactsPath)
$allowed = [IO.Path]::GetFullPath((Join-Path $root 'artifacts'))
if ($artifacts -ne $allowed -and -not $artifacts.StartsWith($allowed + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Output must be inside workspace artifacts.' }
function Checked([scriptblock]$Action) { & $Action; if ($LASTEXITCODE -ne 0) { throw "Command exited $LASTEXITCODE" } }
Push-Location $root
$previousOs = $env:OS
try {
    Checked { dotnet build Maomi.LLM.slnx -c Release -p:MaomiAppFramework=net11.0 }
    Checked { dotnet tests/Maomi.LLM.Runtime.Tests/bin/Release/net11.0/Maomi.LLM.Runtime.Tests.dll --suite all --fixtures tests/fixtures }
    Checked { pwsh -NoProfile -File tests/Maomi.LLM.Cli.Tests.ps1 -CliPath src/Maomi.LLM.Cli/bin/Release/net11.0/Maomi.LLM.Cli.dll }
    # Work around this tool host's missing OS variable only in the current process; never set a global variable.
    $env:OS = 'Windows_NT'
    $cliOut = Join-Path $artifacts 'cli/win-x64'
    $testsOut = Join-Path $artifacts 'tests/win-x64'
    # Sequential: both projects share Runtime intermediate outputs.
    Checked { dotnet publish src/Maomi.LLM.Cli -c Release -r win-x64 -p:PublishAot=true -p:StripSymbols=true -o $cliOut }
    Checked { dotnet publish tests/Maomi.LLM.Runtime.Tests -c Release -r win-x64 -p:PublishAot=true -p:StripSymbols=true -o $testsOut }
    Checked { & (Join-Path $testsOut 'Maomi.LLM.Runtime.Tests.exe') --suite all --fixtures tests/fixtures }
    Checked { pwsh -NoProfile -File tests/Maomi.LLM.Cli.Tests.ps1 -CliPath (Join-Path $cliOut 'Maomi.LLM.Cli.exe') }
    Checked { & (Join-Path $cliOut 'Maomi.LLM.Cli.exe') inspect tests/fixtures/jev/maomi-jev-reference.gguf --json }
    Checked { & (Join-Path $cliOut 'Maomi.LLM.Cli.exe') run-jev tests/fixtures/jev/maomi-jev-reference.gguf --events tests/fixtures/jev/events.jsonl }
    # Preserve upstream license text beside the binary; all notice files count toward the gate/archive.
    $assets = Get-Content src/Maomi.LLM.Cli/obj/project.assets.json -Raw | ConvertFrom-Json
    if ('Microsoft.DotNet.ILCompiler/11.0.0' -notin $assets.libraries.PSObject.Properties.Name) { throw 'Review bundled .NET notice provenance for changed compiler version.' }
    Copy-Item tools/publish-notices/* -Destination $cliOut
    $files = @(Get-ChildItem $cliOut -File -Recurse | ForEach-Object {
        [ordered]@{name=[IO.Path]::GetRelativePath($cliOut,$_.FullName);bytes=$_.Length;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash}
    })
    [long]$total = 0
    foreach ($file in $files) { $total += $file.bytes }
    if ($total -gt 32MB) { throw "Complete CLI publish directory exceeds 32MiB: $total" }
    $tag = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
    $zip = Join-Path $artifacts "maomi-cli-win-x64-$tag.zip"
    [IO.Compression.ZipFile]::CreateFromDirectory($cliOut,$zip)
    $unpack = Join-Path $artifacts "unpacked-$tag"
    [IO.Compression.ZipFile]::ExtractToDirectory($zip,$unpack)
    $unpackedBytes = (Get-ChildItem $unpack -Recurse -File | Measure-Object Length -Sum).Sum
    foreach ($file in $files) {
        if ((Get-FileHash (Join-Path $unpack $file.name) -Algorithm SHA256).Hash -ne $file.sha256) { throw 'Archive roundtrip mismatch' }
    }
    $evidence = [ordered]@{rid='win-x64';symbols='Default Release PDBs retained and counted; StripSymbols=true';files=$files;directoryBytes=$total;zip=$zip;zipBytes=(Get-Item $zip).Length;zipSha256=(Get-FileHash $zip -Algorithm SHA256).Hash;unpackedBytes=$unpackedBytes}
    $evidence | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $artifacts "release-evidence-$tag.json")
    $evidence | ConvertTo-Json -Depth 5
} finally { $env:OS=$previousOs; Pop-Location }
# Real console signal check needs a console. Separately run in a terminal:
# <python.exe> tests/cli_signal_test.py --cli <JIT dll or NativeAOT exe>
