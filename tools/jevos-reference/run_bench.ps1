param([string]$OutputRoot = 'artifacts/jevos-ben-final')
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$root = [IO.Path]::GetFullPath((Join-Path $repo $OutputRoot))
$allowed = [IO.Path]::GetFullPath((Join-Path $repo 'artifacts')) + [IO.Path]::DirectorySeparatorChar
if (-not $root.StartsWith($allowed, [StringComparison]::OrdinalIgnoreCase)) { throw 'Output must be in workspace artifacts.' }
if (Test-Path -LiteralPath $root) { throw 'Use a fresh benchmark directory.' }
New-Item -ItemType Directory -Path $root | Out-Null
Push-Location $repo
$jevTieredBefore = [Environment]::GetEnvironmentVariable('DOTNET_TieredCompilation', 'Process')
try {
    $env:DOTNET_TieredCompilation = '0'
    dotnet build benchmarks/Maomi.LLM.JevOS.Benchmarks -c Release --artifacts-path (Join-Path $root 'build') *> (Join-Path $root 'build.log')
    if ($LASTEXITCODE -ne 0) { throw 'JevOS ben build failed.' }
    $dll = Join-Path $root 'build/bin/Maomi.LLM.JevOS.Benchmarks/release/Maomi.LLM.JevOS.Benchmarks.dll'
    $manifest = @()
    foreach ($case in @(
        @{ Name='jit-auto-1x1'; Mode='auto'; Threads=1; Sessions=1; Iterations=3; Warmup=1 },
        @{ Name='jit-scalar-1x1'; Mode='scalar'; Threads=1; Sessions=1; Iterations=1; Warmup=0 },
        @{ Name='jit-auto-2x2'; Mode='auto'; Threads=2; Sessions=2; Iterations=1; Warmup=0 }
    )) {
        $jevBenchArguments = @($dll, '--mode', $case.Mode, '--threads', [string]$case.Threads, '--sessions', [string]$case.Sessions,
            '--iterations', [string]$case.Iterations, '--warmup', [string]$case.Warmup, '--json', (Join-Path $root ($case.Name+'.json')))
        & dotnet @jevBenchArguments *> (Join-Path $root ($case.Name+'.log'))
        if ($LASTEXITCODE -ne 0) { throw ('Benchmark failed: '+$case.Name) }
        $manifest += [ordered]@{name=$case.Name;command=@('dotnet')+$jevBenchArguments;exitCode=$LASTEXITCODE}
    }
    $native = Join-Path $repo 'artifacts/jevos-aot/Maomi.LLM.JevOS.Benchmarks.exe'
    if (Test-Path -LiteralPath $native) {
        $jevBenchArguments = @('--mode', 'auto', '--threads', '1', '--sessions', '1', '--iterations', '1', '--warmup', '0', '--json', (Join-Path $root 'aot-auto-1x1.json'))
        & $native @jevBenchArguments *> (Join-Path $root 'aot-auto-1x1.log')
        if ($LASTEXITCODE -ne 0) { throw 'AOT ben failed.' }
        $manifest += [ordered]@{name='aot-auto-1x1';command=@($native)+$jevBenchArguments;exitCode=$LASTEXITCODE;exeSha256=(Get-FileHash -LiteralPath $native -Algorithm SHA256).Hash.ToLowerInvariant()}
    }
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $root 'commands.json') -Encoding utf8
    Get-ChildItem -LiteralPath $root -Filter '*.json' -File | Where-Object Name -ne 'commands.json' | ForEach-Object {
        $report = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
        [pscustomobject]@{name=$_.BaseName;runtime=$report.runtime;mode=$report.selectedMode;threads=$report.threads;sessions=$report.sessions;p50Ms=$report.p50Ms;p95Ms=$report.p95Ms;requestsPerSecond=$report.requestsPerSecond;reserved=$report.reservedAfterDispose}
    } | Format-Table -AutoSize
} finally {
    [Environment]::SetEnvironmentVariable('DOTNET_TieredCompilation', $jevTieredBefore, 'Process')
    Pop-Location
}
