param(
    [ValidateSet('basic','real')][string]$Lane = 'basic',
    [string]$ArtifactsRoot = ('artifacts/community-ci/' + [guid]::NewGuid().ToString('N')),
    [switch]$Aot
)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root = [IO.Path]::GetFullPath((Join-Path $repo $ArtifactsRoot))
$allowed = (Join-Path $repo 'artifacts') + [IO.Path]::DirectorySeparatorChar
if (-not $root.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)) { throw 'Artifacts must stay under workspace artifacts.' }
if (Test-Path -LiteralPath $root) { throw 'Use a fresh stage path.' }
New-Item -ItemType Directory -Path $root | Out-Null
function Checked([scriptblock]$Action) { & $Action; if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
Push-Location $repo
try {
    if ($Lane -eq 'basic') {
        Checked { dotnet build tests/Maomi.LLM.CoreOnly.Tests -c Release --artifacts-path (Join-Path $root 'core-build') }
        Checked { dotnet (Join-Path $root 'core-build/bin/Maomi.LLM.CoreOnly.Tests/release/Maomi.LLM.CoreOnly.Tests.dll') --fixtures tests/fixtures }
        Checked { dotnet build tests/Maomi.LLM.Video.Tests -c Release --artifacts-path (Join-Path $root 'video-build') }
        Checked { dotnet (Join-Path $root 'video-build/bin/Maomi.LLM.Video.Tests/release/Maomi.LLM.Video.Tests.dll') --ffmpeg-abi }
        Checked { dotnet (Join-Path $root 'video-build/bin/Maomi.LLM.Video.Tests/release/Maomi.LLM.Video.Tests.dll') --ffmpeg-fixtures }
        Checked { dotnet build tests/Maomi.LLM.CommunityDecision.Tests -c Release --artifacts-path (Join-Path $root 'models-build') }
        Checked { dotnet build src/Maomi.LLM.Cli -c Release --artifacts-path (Join-Path $root 'cli-build') }
        Write-Output 'SKIP real-model lane: basic lane intentionally uses no model assets; no model numeric qualification claimed.'
        [ordered]@{lane='basic';core='passed';realModels='skipped';reason='Opt-in real lane requires fixed weights and independent references.'} | ConvertTo-Json | Set-Content (Join-Path $root 'lane-result.json')
    } else {
        $old = 'artifacts/jevos-inference-migration/20261209-model-expansion-01a25920'
        $required = @(
            'G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf',
            'G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf',
            'G:/models/maomi-bench/verdict-small/model.safetensors',
            'G:/models/maomi-bench/verdict-small/verdict-small-maomi-f32.gguf',
            'G:/models/maomi-bench/watt-flash-0.1/model.safetensors',
            'G:/models/maomi-bench/watt-flash-0.1/watt-flash-0.1-maomi-f32.gguf',
            "$old/verdict-small-reference.json", "$old/watt-flash-0.1-reference.json", "$old/watt-edge-reference.json", "$old/jevos-v5-reference.json"
        )
        $reference = if ($env:MAOMI_DECISION_REFERENCE) { $env:MAOMI_DECISION_REFERENCE } else { 'artifacts/community-decision-integration/20261209-01a259a1/reference-v4' }
        $required += @("$reference/verdict-extension.json", "$reference/watt-extension.json", "$reference/verdict-decode-reference.json")
        $missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_) })
        if ($missing.Count -ne 0) {
            [ordered]@{lane='real';status='failed-preflight';missing=$missing} | ConvertTo-Json | Set-Content (Join-Path $root 'lane-result.json')
            throw ('Explicit real-model lane has missing assets: ' + ($missing -join ', '))
        }
        $env:MAOMI_DECISION_OUTPUT = Join-Path $root 'results'
        Checked { dotnet build tests/Maomi.LLM.CommunityDecision.Tests -c Release --artifacts-path (Join-Path $root 'real-build') }
        Checked { dotnet (Join-Path $root 'real-build/bin/Maomi.LLM.CommunityDecision.Tests/release/Maomi.LLM.CommunityDecision.Tests.dll') --suite all }
        if ($Aot) {
            Checked { dotnet publish tests/Maomi.LLM.CommunityDecision.Tests -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=avx2 --artifacts-path (Join-Path $root 'aot-build') -o (Join-Path $root 'aot') }
            $env:MAOMI_DECISION_OUTPUT = Join-Path $root 'aot-results'
            Checked { & (Join-Path $root 'aot/Maomi.LLM.CommunityDecision.Tests.exe') --suite all }
        }
        [ordered]@{lane='real';status='passed';aot=[bool]$Aot} | ConvertTo-Json | Set-Content (Join-Path $root 'lane-result.json')
    }
} finally { Pop-Location }
