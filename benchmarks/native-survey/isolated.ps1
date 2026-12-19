param(
    [Parameter(Mandatory)][string]$Output,
    [string]$Models = 'G:\models\maomi-bench',
    [string[]]$Profiles = @(),
    [ValidateRange(30, 86400)][int]$TimeoutSeconds = 10800
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory.' }
if (-not $IsWindows) { throw 'The fixed affinity masks require Windows x64.' }
$root = (New-Item -ItemType Directory -Path $Output).FullName
$allProfiles = @(
    'Plamo', 'Hunyuan', 'm2m100-418m', 'small100',
    'jevembed-kalm-mini', 'jevembed-qwen3-0.6b', 'jevos-v4', 'jevos-v5',
    'marian-q8_0', 'marian-f16', 'marian-f32',
    'minilm-q8_0', 'minilm-f16', 'minilm-f32', 'minilm-safe',
    'bge-small-en-v1.5', 'bge-small-zh-v1.5', 'e5-small-v2', 'gte-small',
    'granite-embedding-small-english-r2', 'all-mpnet-base-v2',
    'multilingual-e5-small', 'paraphrase-multilingual-MiniLM-L12-v2',
    'nomic-embed-text-v1.5', 'verdict-small-gguf', 'verdict-small-safe',
    'watt-flash-0.1-gguf', 'watt-flash-0.1-safe', 'jev-event'
)
if ($Profiles.Count -eq 0) { $Profiles = $allProfiles }
$unknown = @($Profiles | Where-Object { $_ -notin $allProfiles })
if ($unknown.Count -ne 0) { throw "Unknown profiles: $($unknown -join ', ')" }

$name = 'Maomi.LLM.ModelScaling.Benchmarks'
dotnet build (Join-Path $PSScriptRoot "../$name") -c Release --artifacts-path "$root/build" -p:NuGetAudit=false -v:q -m:4
if ($LASTEXITCODE) { throw "Build failed for $name." }
$app = (Resolve-Path "$root/build/bin/$name/release/$name.exe").Path
. "$PSScriptRoot/../BenchmarkProcess.ps1"
$gpuProbe = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$resources = [Collections.Generic.List[object]]::new()

foreach ($profile in $Profiles) {
    foreach ($lanes in 1,4) {
        Write-Host "Running $profile ($lanes lanes)"
        $stdoutPath = Join-Path $root "$profile-$lanes.stdout.csv"
        $stderrPath = Join-Path $root "$profile-$lanes.stderr.log"
        $environment = @{
            DOTNET_PROCESSOR_COUNT = "$lanes"
            DOTNET_TieredCompilation = '0'
            TRANSLATION_CPU_MASK = if ($lanes -eq 1) { '256' } else { '1360' }
            MAOMI_SURVEY_LANES = "$lanes"
            MAOMI_SURVEY_LONG = '0'
            MAOMI_SURVEY_WARM_ALL = '1'
        }
        $execution = Invoke-BenchmarkProcess -FilePath $app -ArgumentList @($Models, '--survey', $profile) `
            -Environment $environment -ArtifactPath $app -TimeoutSeconds $TimeoutSeconds
        $execution.StandardOutput | Set-Content -LiteralPath $stdoutPath -Encoding utf8
        $execution.StandardError | Set-Content -LiteralPath $stderrPath -Encoding utf8
        $rows = @(Import-Csv -LiteralPath $stdoutPath)
        if ($execution.ExitCode -ne 0 -or $rows.Count -ne 1 -or $rows[0].profile -ne $profile -or
            [int]$rows[0].lanes -ne $lanes -or [int]$rows[0].logical -ne $lanes -or
            -not (Test-Path -LiteralPath $rows[0].modelPath -PathType Leaf) -or
            [long]$rows[0].modelBytes -ne (Get-Item -LiteralPath $rows[0].modelPath).Length -or
            [long]$rows[0].managedHeapPeakBytes -le 0 -or
            $rows[0].modelSha256 -notmatch '^[0-9a-f]{64}$') {
            throw "$profile ($lanes lanes) failed with exit code $($execution.ExitCode). See $stderrPath."
        }
        $resources.Add([pscustomobject][ordered]@{
            profile = $profile
            lanes = $lanes
            exitCode = $execution.ExitCode
            wallMs = $execution.WallMs
            sampledPeakWorkingSetBytes = $execution.SampledPeakWorkingSetBytes
            sampledPeakPrivateBytes = $execution.SampledPeakPrivateBytes
            sampledPeakGpuMiB = $execution.SampledGpuPeakMiB
            peakWorkingSetBytes = $execution.PeakWorkingSetBytes
            peakPrivateBytes = $execution.PeakPrivateBytes
            peakGpuMiB = $execution.GpuPeakMiB
            gpuProbeStatus = $execution.GpuStatus
            gpuBackend = 'cpu'
            samples = $execution.ResourceSamples
            resourceSampleIntervalMs = $execution.ResourceSampleIntervalMs
            gpuResourceSampleIntervalMs = $execution.GpuResourceSampleIntervalMs
            benchmarkArtifactIdentitySha256 = $execution.ArtifactIdentitySha256
            benchmarkArtifactFiles = $execution.ArtifactFiles
            timestampUtc = [DateTime]::UtcNow.ToString('O')
        })
    }
}

$allRows = @()
foreach ($profile in $Profiles) {
    foreach ($lanes in 1,4) {
        $allRows += Import-Csv -LiteralPath (Join-Path $root "$profile-$lanes.stdout.csv")
    }
}
$expectedRows = 2 * $Profiles.Count
if ($allRows.Count -ne $expectedRows) { throw "Expected $expectedRows measurement rows, got $($allRows.Count)." }
$allRows | Export-Csv -LiteralPath (Join-Path $root 'survey.csv') -Encoding utf8
$resources | Export-Csv -LiteralPath (Join-Path $root 'process-resources.csv') -Encoding utf8
$resourceByProfile = @{}
foreach ($resource in $resources) { $resourceByProfile["$($resource.profile)-$($resource.lanes)"] = $resource }
function Get-Percentile([double[]]$Values, [double]$Fraction) {
    $sorted = @($Values | Sort-Object)
    return [double]$sorted[[Math]::Max(0, [Math]::Ceiling($Fraction * $sorted.Count) - 1)]
}
function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $middle = [int]($sorted.Count / 2)
    if (($sorted.Count % 2) -eq 1) { return [double]$sorted[$middle] }
    return ([double]$sorted[$middle - 1] + [double]$sorted[$middle]) / 2
}
$summary = foreach ($row in $allRows) {
    [double[]]$latencies = $row.latencies_ms -split '\s+'
    $resource = $resourceByProfile["$($row.profile)-$($row.lanes)"]
    [pscustomobject][ordered]@{
        profile = $row.profile
        format = $row.format
        lanes = [int]$row.lanes
        weight_bytes = [long]$row.weight_bytes
        load_ms = [double]$row.load_ms
        model_load_ms = [double]$row.model_load_ms
        session_init_ms = [double]$row.session_init_ms
        first_ms = [double]$row.first_ms
        p50_ms = [Math]::Round((Get-Median $latencies), 6)
        p95_ms = [Math]::Round((Get-Percentile $latencies .95), 6)
        p99_ms = [Math]::Round((Get-Percentile $latencies .99), 6)
        requests_per_second = [Math]::Round([int]$row.requests * 1000 / [double]$row.wall_ms, 6)
        cpu_ms_per_request = [Math]::Round([double]$row.cpu_ms / [int]$row.requests, 6)
        managed_bytes_per_request = [Math]::Round([double]$row.managed_bytes / [int]$row.requests, 6)
        controlled_peak_bytes = [long]$row.peak_controlled
        working_set_bytes = [long]$row.working_set_bytes
        peak_working_set_bytes = [long]$row.peak_working_set_bytes
        private_bytes = [long]$row.private_bytes
        working_set_before_load_bytes = [long]$row.working_set_before_load_bytes
        working_set_after_load_bytes = [long]$row.working_set_after_load_bytes
        working_set_after_first_bytes = [long]$row.working_set_after_first_bytes
        private_before_load_bytes = [long]$row.private_before_load_bytes
        private_after_load_bytes = [long]$row.private_after_load_bytes
        private_after_first_bytes = [long]$row.private_after_first_bytes
        load_cpu_ms = [double]$row.load_cpu_ms
        load_managed_bytes = [long]$row.load_managed_bytes
        first_cpu_ms = [double]$row.first_cpu_ms
        first_managed_bytes = [long]$row.first_managed_bytes
        model_input_path = $row.modelPath
        model_input_bytes = [long]$row.modelBytes
        model_input_sha256 = $row.modelSha256.ToLowerInvariant()
        managed_heap_peak_bytes = [long]$row.managedHeapPeakBytes
        process_sampled_peak_working_set_bytes = [long]$resource.sampledPeakWorkingSetBytes
        process_sampled_peak_private_bytes = [long]$resource.sampledPeakPrivateBytes
        process_sampled_peak_gpu_mib = $resource.sampledPeakGpuMiB
        process_peak_working_set_bytes = [long]$resource.peakWorkingSetBytes
        process_peak_private_bytes = [long]$resource.peakPrivateBytes
        process_peak_gpu_mib = $resource.peakGpuMiB
        gpu_probe_status = $resource.gpuProbeStatus
        resource_samples = [int]$resource.samples
        resource_sample_interval_ms = [int]$resource.resourceSampleIntervalMs
        benchmark_artifact_identity_sha256 = $resource.benchmarkArtifactIdentitySha256
        backend = $row.backend
    }
}
$summary | Export-Csv -LiteralPath (Join-Path $root 'summary.csv') -Encoding utf8
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed
$memory = Get-CimInstance Win32_ComputerSystem | Select-Object -ExpandProperty TotalPhysicalMemory
$gpu = if ($gpuProbe) { (& $gpuProbe.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null) -join '; ' } else { 'unavailable' }
[ordered]@{
    schemaVersion = 1
    timestampUtc = [DateTime]::UtcNow.ToString('O')
    commit = (git rev-parse HEAD).Trim()
    dotnet = (dotnet --version).Trim()
    os = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    cpu = $cpu
    physicalMemoryBytes = $memory
    gpu = $gpu
    modelRoot = (Resolve-Path -LiteralPath $Models).Path
    affinity = [ordered]@{ one = 256; four = 1360 }
    tieredCompilation = 0
    backend = 'cpu'
    pageCachePolicy = 'fresh process; no forced page-cache eviction'
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $root 'environment.json') -Encoding utf8
