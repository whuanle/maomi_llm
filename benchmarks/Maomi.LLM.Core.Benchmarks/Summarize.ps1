param([string]$EvidenceRoot = 'artifacts/core-performance-20261209', [int]$Rounds = 3)
$ErrorActionPreference = 'Stop'
function Read-Report([string]$Name) { Get-Content -LiteralPath (Join-Path $EvidenceRoot $Name) -Raw | ConvertFrom-Json }
function Median($Values) { $ordered = @($Values | Sort-Object); if ($ordered.Count % 2) { $ordered[[int][Math]::Floor($ordered.Count / 2)] } else { ($ordered[$ordered.Count / 2 - 1] + $ordered[$ordered.Count / 2]) / 2 } }
$loads = @(); $kernels = @(); $models = @()
foreach ($stage in @('before','after')) {
    $loadReports = @(1..$Rounds | ForEach-Object { Read-Report "round-$_-$stage-load.json" })
    foreach ($count in @(64,1024,4096,16384)) {
        foreach ($operation in @('inspect','load-dispose')) {
            $entries = @($loadReports.Measurements | Where-Object { $_.TensorCount -eq $count -and $_.Operation -eq $operation })
            if (@($entries | Where-Object FinalReservedBytes -ne 0).Count) { throw 'Loader budget not zero.' }
            $loads += [pscustomobject]@{stage=$stage; tensors=$count; operation=$operation; medianMs=(Median $entries.Milliseconds); allocatedBytes=(Median $entries.AllocatedBytes); controlledHighWaterBytes=(Median $entries.ControlledHighWaterBytes)}
        }
    }
    foreach ($provider in @('gemm','q8','q4','f16')) {
        $entries = @(1..$Rounds | ForEach-Object { (Read-Report "round-$_-$stage-$provider.json").results[0] })
        if (@($entries | Where-Object controlledReservedAfterBytes -ne 0).Count) { throw 'Kernel budget not zero.' }
        $kernels += [pscustomobject]@{stage=$stage; provider=$provider; medianP50Us=(Median $entries.p50Us); medianThroughput=(Median $entries.throughputPerSecond); controlledHighWaterBytes=(Median $entries.controlledHighWaterBytes); checksum=$entries[0].checksum; throughputs=@($entries.throughputPerSecond)}
    }
    $modelReports = @(1..$Rounds | ForEach-Object { Read-Report "round-$_-$stage-minilm.json" })
    foreach ($id in @('minilm-l6-v2-f32','minilm-l6-v2-f16','minilm-l6-v2-q8_0')) {
        $entries = @($modelReports.models | Where-Object { $_.model.id -eq $id })
        if (@($entries | Where-Object { $_.status -ne 'SupportedAndValidated' -or $_.reservedAfterBytes -ne 0 -or $_.activeSessionsAfter -ne 0 }).Count) { throw "Model validation failed: $id" }
        foreach ($workload in @('short','medium64','max256')) {
            $workloads = @($entries.workloads | Where-Object name -eq $workload)
            $models += [pscustomobject]@{stage=$stage; model=$id; workload=$workload; medianP50Ms=(Median $workloads.p50Ms); p50Samples=@($workloads.p50Ms); managedBytesPerRun=(Median $workloads.managedBytesPerRun); controlledWithSessionsBytes=(Median $workloads.controlledWithSessionsBytes); modelLoadMs=(Median $entries.loadMs)}
        }
    }
}
foreach ($provider in @('gemm','q8','q4','f16')) {
    $pair = @($kernels | Where-Object provider -eq $provider)
    if ($pair[0].checksum -ne $pair[1].checksum) { throw "Kernel checksum changed: $provider" }
}
$summary = [pscustomobject]@{ rounds=$Rounds; loads=$loads; kernels=$kernels; models=$models; notes='Medians pool 21 raw loader samples or take median of three per-process p50/throughput values. Affinity mask 0x1, tiered JIT off, warm OS pages. Harness allocations are not kernel allocations.' }
$summary | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $EvidenceRoot 'summary.json')
$loads | Format-Table stage,tensors,operation,medianMs,allocatedBytes
$kernels | Format-Table stage,provider,medianP50Us,medianThroughput
$models | Format-Table stage,model,workload,medianP50Ms,modelLoadMs
