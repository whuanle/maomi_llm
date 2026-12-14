param(
    [Parameter(Mandatory)][string]$Before,
    [Parameter(Mandatory)][string]$After,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$Inputs,
    [Parameter(Mandatory)][string]$Csv,
    [long]$Affinity = 256,
    [int]$Rounds = 4,
    [switch]$CompareTop1
)
$ErrorActionPreference = 'Stop'
$old = $env:DOTNET_PROCESSOR_COUNT, $env:DOTNET_TieredCompilation, $env:ONNX_BENCH_AFFINITY
try {
    $env:DOTNET_PROCESSOR_COUNT = '1'
    $env:DOTNET_TieredCompilation = '0'
    $env:ONNX_BENCH_AFFINITY = "$Affinity"
    $apps = @{before=$Before; after=$After}
    if ($CompareTop1) {
        $apps = @{full=$Before; top1=$After; blank=$After}
        $orders = 'full top1 blank','blank top1 full','top1 blank full','full blank top1','blank full top1','top1 full blank'
    }
    $models = @{v5=$V5; v6=$V6}
    $measurements = foreach ($round in 1..$Rounds) {
        foreach ($version in 'v5','v6') {
            $order = if ($round % 2) { 'before','after' } else { 'after','before' }
            if ($CompareTop1) { $order = $orders[($round - 1) % $orders.Length] -split ' ' }
            foreach ($tag in $order) {
                $flags = @()
                if ($tag -in 'top1','blank') { $flags += '--top1' }
                if ($tag -eq 'blank') { $flags += '--blank' }
                $lines = & $apps[$tag] $models[$version] --bench $Inputs --fast @flags
                if ($LASTEXITCODE -ne 0) { throw "Failed to measure $tag $version" }
                $record = [ordered]@{round=$round;model=$version;build=$tag}
                foreach ($pair in ($lines -split ' ')) {
                    $key, $value = $pair -split '=', 2
                    $record[$key] = $value
                }
                if ($record.fp32 -ne 'True' -or !$record.p50) { throw "FP32 benchmark unavailable" }
                if ($tag -in 'top1','blank' -and $record.packed -ne 'True') { throw "Expected a packed projection" }
                Write-Host "$round $version $tag $($record.p50) ms"
                [pscustomobject]$record
            }
        }
    }
    $measurements | Export-Csv -LiteralPath $Csv
}
finally {
    $env:DOTNET_PROCESSOR_COUNT, $env:DOTNET_TieredCompilation, $env:ONNX_BENCH_AFFINITY = $old
}
