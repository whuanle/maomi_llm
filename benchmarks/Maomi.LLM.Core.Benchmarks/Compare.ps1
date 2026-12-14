param(
    [string]$EvidenceRoot = 'artifacts/core-performance-20261209',
    [int]$Rounds = 3
)
$ErrorActionPreference = 'Stop'
if ($Rounds -lt 1 -or $Rounds -gt 10) { throw 'Rounds must be 1..10.' }
$evidencePath = (Resolve-Path -LiteralPath $EvidenceRoot).Path
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$previousAffinity = $process.ProcessorAffinity
$previousTiering = $env:DOTNET_TieredCompilation
function Run-Benchmark([string]$App, [string[]]$Arguments, [string]$Log) {
    & dotnet $App @Arguments > $Log
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath $Log -Tail 20; throw "Benchmark failed: $App" }
}
try {
    # This shell and its child processes only. Restore in finally; no host-wide policy change.
    $process.ProcessorAffinity = [IntPtr]1
    $env:DOTNET_TieredCompilation = '0'
    [pscustomobject]@{ affinityMask = '0x1'; tieredCompilation = '0'; rounds = $Rounds; timestampUtc = [DateTime]::UtcNow.ToString('O'); note = 'Sequential warm-cache processes; stage order alternates. No disk-cache eviction.' } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidencePath 'measurement-environment.json')
    for ($round = 1; $round -le $Rounds; $round++) {
        $stages = if ($round % 2 -eq 1) { @('before','after') } else { @('after','before') }
        foreach ($stage in $stages) {
            $prefix = Join-Path $evidencePath "round-$round-$stage"
            Run-Benchmark (Join-Path $evidencePath "$stage-core/Maomi.LLM.Core.Benchmarks.dll") @("$prefix-load.json") "$prefix-load.log"
            foreach ($provider in @('gemm','q8','q4','f16')) {
                Run-Benchmark (Join-Path $evidencePath "$stage-bench/Maomi.LLM.Benchmarks.dll") @('--provider',$provider,'--mode','auto','--fma','disabled','--duration-ms','1500','--warmup','8','--json',"$prefix-$provider.json") "$prefix-$provider.log"
            }
            Run-Benchmark (Join-Path $evidencePath "$stage-embedding/Maomi.LLM.Embedding.Benchmarks.dll") @('--model-root','artifacts/models/gguf','--manifest',(Join-Path $evidencePath 'minilm.json'),'--json',"$prefix-minilm.json",'--mode','auto','--warmup','2','--iterations','5') "$prefix-minilm.log"
            Write-Output "Completed round $round $stage"
        }
    }
} finally {
    $process.ProcessorAffinity = $previousAffinity
    $env:DOTNET_TieredCompilation = $previousTiering
}
