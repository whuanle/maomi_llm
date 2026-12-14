param(
    [string]$ModelRoot = 'G:\models\maomi-bench',
    [string]$OutputDirectory = 'artifacts\community-reference\results',
    [int]$DurationMs = 2000,
    [switch]$Download,
    [switch]$References
)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
if ($DurationMs -lt 100 -or $DurationMs -gt 3600000) { throw 'DurationMs must be 100..3600000.' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
if ($Download) {
    & python tools/model-bench/download.py --root $ModelRoot
    if ($LASTEXITCODE -ne 0) { throw 'Model download/integrity verification failed.' }
}
& dotnet build Maomi.LLM.slnx -c Release
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
$buildFiles = @(
    'benchmarks/Maomi.LLM.Benchmarks/bin/Release/net10.0/Maomi.LLM.Benchmarks.dll',
    'benchmarks/Maomi.LLM.Benchmarks/bin/Release/net10.0/Maomi.LLM.Runtime.dll',
    'global.json',
    'Directory.Build.props'
)
$buildManifest = [ordered]@{
    timestamp = (Get-Date -Format o)
    sdk = (& dotnet --version)
    files = @($buildFiles | ForEach-Object {
        [ordered]@{ path = (Resolve-Path -LiteralPath $_).Path; bytes = (Get-Item -LiteralPath $_).Length; sha256 = (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash }
    })
}
$buildManifest | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $OutputDirectory 'engine-build.json')
$ben = 'benchmarks/Maomi.LLM.Benchmarks/bin/Release/net10.0/Maomi.LLM.Benchmarks.dll'
& dotnet $ben --catalog (Join-Path $ModelRoot 'catalog.lock.json') --model-root $ModelRoot --json (Join-Path $OutputDirectory 'maomi-catalog.json')
if ($LASTEXITCODE -ne 0) { throw 'Catalog contains incomplete or invalid assets. Inspect maomi-catalog.json.' }

# Keep the existing 21KB recurrent event model as an engineering baseline. It
# is separate from the three community text decision candidates.
$eventRoot = Join-Path $ModelRoot '_engine-baseline\jev-event-reference'
New-Item -ItemType Directory -Force -Path $eventRoot | Out-Null
foreach ($name in @('maomi-jev-reference.gguf', 'ebpf_jev_model.bin', 'parity_vectors.json', 'events.jsonl', 'SOURCE.md', 'llm-asm-LICENSE.txt', 'export-manifest.json')) {
    $source = Join-Path 'tests\fixtures\jev' $name
    $destination = Join-Path $eventRoot $name
    if (Test-Path -LiteralPath $destination) {
        if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash) { throw "Existing baseline differs: $destination" }
    } else { Copy-Item -LiteralPath $source -Destination $destination }
}
$model = Join-Path $eventRoot 'maomi-jev-reference.gguf'
foreach ($mode in @('scalar', 'auto')) {
    foreach ($threads in @(1, 2, 4)) {
        foreach ($sessions in @(1, 4)) {
            foreach ($provider in @('load', 'jev', 'cancel')) {
                $report = Join-Path $OutputDirectory "engine-$provider-$mode-t$threads-s$sessions.json"
                & dotnet $ben --provider $provider --mode $mode --threads $threads --sessions $sessions --duration-ms $DurationMs --warmup 32 --model $model --json $report
                if ($LASTEXITCODE -ne 0) { throw "Engine benchmark failed: $report" }
            }
        }
    }
}
& dotnet tools/Maomi.LLM.ModelProbe/bin/Release/net10.0/Maomi.LLM.ModelProbe.dll verify-jev (Join-Path $eventRoot 'ebpf_jev_model.bin') (Join-Path $eventRoot 'parity_vectors.json')
if ($LASTEXITCODE -ne 0) { throw 'Independent JEV parity failed.' }
if ($References) {
    & python tools/model-bench/run_references.py --model-root $ModelRoot --output $OutputDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Some reference models failed. Raw results are preserved.' }
}
