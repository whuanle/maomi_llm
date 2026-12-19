function Invoke-OcrBenchmark {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Application,
        [Parameter(Mandatory)][string[]]$BenchmarkArguments,
        [Parameter(Mandatory)][string]$ResultPath,
        [ValidateRange(30, 86400)][int]$TimeoutSeconds = 10800
    )

    . "$PSScriptRoot/../BenchmarkProcess.ps1"
    $execution = Invoke-BenchmarkProcess -FilePath $Application -ArgumentList $BenchmarkArguments `
        -ExpectedOutputPath $ResultPath -ArtifactPath $Application -TimeoutSeconds $TimeoutSeconds
    [Console]::Out.Write($execution.StandardOutput)
    if ($execution.StandardError) { [Console]::Error.Write($execution.StandardError) }
    if ($execution.ExitCode) {
        throw "OCR benchmark failed with exit code $($execution.ExitCode)."
    }

    $raw = Get-Content -LiteralPath $ResultPath -Raw
    if ([string]::IsNullOrWhiteSpace($raw)) { throw "OCR benchmark produced an empty result: $ResultPath" }
    if ($BenchmarkArguments[0] -eq 'audit') {
        if ($raw.TrimStart().StartsWith('{')) { throw "Expected preprocessing audit CSV: $ResultPath" }
        return
    }
    if (-not $raw.TrimStart().StartsWith('{')) { throw "Expected OCR benchmark JSON: $ResultPath" }
    $report = $raw | ConvertFrom-Json
    $required = @('version', 'engine', 'dedicated', 'borrowed', 'pooledInputs', 'fp32', 'lanes', 'count', 'repeat', 'warm',
        'load', 'firstMs', 'loadCpuMs', 'loadManagedBytes', 'firstCpuMs', 'firstManagedBytes', 'wallMs', 'cpuMs',
        'allocated', 'controlledPeakBytes', 'peakWorkingSetBytes', 'workingSet', 'privateBytes', 'workingSetBeforeLoad',
        'workingSetAfterLoad', 'workingSetAfterFirst', 'privateBeforeLoad', 'privateAfterLoad', 'privateAfterFirst',
        'modelLoadMs', 'sessionInitMs', 'managedHeapPeakBytes', 'p50Ms', 'p95Ms', 'p99Ms', 'backend', 'gpuPeakMiB', 'affinity',
        'logical', 'framework', 'avx2', 'outputs')
    $missing = @($required | Where-Object { -not $report.PSObject.Properties.Name.Contains($_) })
    if ($missing.Count -ne 0) { throw "OCR result missing fields: $($missing -join ', ')" }
    $engine = [string]$BenchmarkArguments[0]
    $lanes = [int]$BenchmarkArguments[1]
    $count = [int]$BenchmarkArguments[2]
    $repeat = [int]$BenchmarkArguments[3]
    if ($engine -eq 'simd') {
        if ($null -ne $report.controlledPeakBytes) {
            throw "Simd OCR must leave controlledPeakBytes null: $ResultPath"
        }
    } elseif ($engine -in 'maomi','onnx','aligned') {
        if ($null -eq $report.controlledPeakBytes -or [long]$report.controlledPeakBytes -lt 0) {
            throw "Maomi OCR must report Runtime controlledPeakBytes: $ResultPath"
        }
    } else {
        throw "Unknown OCR engine '$engine': $ResultPath"
    }
    if ($null -ne $report.gpuPeakMiB) {
        throw "OCR process GPU metrics must be supplied by the external sampler: $ResultPath"
    }
    if ([long]$report.managedHeapPeakBytes -le 0 -or [double]$report.modelLoadMs -lt 0 -or
        [double]$report.sessionInitMs -lt 0 -or
        [Math]::Abs([double]$report.load - [double]$report.modelLoadMs - [double]$report.sessionInitMs) -gt 0.001) {
        throw "OCR load and managed-heap metrics are invalid: $ResultPath"
    }
    if ($report.engine -ne $engine -or [int]$report.lanes -ne $lanes -or
        [int]$report.count -ne $count -or [int]$report.repeat -ne $repeat -or
        [int]$report.logical -ne $lanes) {
        throw "OCR result configuration does not match the requested process: $ResultPath"
    }
    if (@($report.outputs).Count -ne ($count * $repeat)) {
        throw "OCR result sample count is stale or incomplete: $ResultPath"
    }
    if ($execution.GpuStatus -in 'unavailable','probe_error','no_process_samples' -and
        $null -ne $execution.GpuPeakMiB) {
        throw "GPU metrics are inconsistent with probe status '$($execution.GpuStatus)'."
    }
    $modelRoot = [IO.Path]::GetFullPath([string]$BenchmarkArguments[7])
    $modelFile = if ($engine -eq 'maomi') {
        Join-Path $modelRoot $(if ([string]$BenchmarkArguments[6] -eq 'v4') { 'rec-f32.gguf' } else { 'model-f32.gguf' })
    } else {
        Join-Path $modelRoot 'original.onnx'
    }
    if (-not (Test-Path -LiteralPath $modelFile -PathType Leaf)) {
        throw "OCR benchmark model input is missing: $modelFile"
    }
    $modelInfo = Get-Item -LiteralPath $modelFile
    $report | Add-Member NoteProperty schemaVersion 1 -Force
    $report | Add-Member NoteProperty processId $execution.ProcessId -Force
    $report | Add-Member NoteProperty processStartedUtc $execution.StartedUtc -Force
    $report | Add-Member NoteProperty gpuPeakMiB $execution.GpuPeakMiB -Force
    $report | Add-Member NoteProperty sampledGpuPeakMiB $execution.SampledGpuPeakMiB -Force
    $report | Add-Member NoteProperty gpuProbeStatus $execution.GpuStatus -Force
    $report | Add-Member NoteProperty gpuResourceSamples $execution.GpuResourceSamples -Force
    $report | Add-Member NoteProperty processSampledPeakWorkingSetBytes $execution.SampledPeakWorkingSetBytes -Force
    $report | Add-Member NoteProperty processSampledPeakPrivateBytes $execution.SampledPeakPrivateBytes -Force
    $report | Add-Member NoteProperty processPeakWorkingSetBytes $execution.PeakWorkingSetBytes -Force
    $report | Add-Member NoteProperty processPeakPrivateBytes $execution.PeakPrivateBytes -Force
    $report | Add-Member NoteProperty processWallMs $execution.WallMs -Force
    $report | Add-Member NoteProperty resourceSamples $execution.ResourceSamples -Force
    $report | Add-Member NoteProperty resourceSampleIntervalMs $execution.ResourceSampleIntervalMs -Force
    $report | Add-Member NoteProperty gpuResourceSampleIntervalMs $execution.GpuResourceSampleIntervalMs -Force
    $report | Add-Member NoteProperty benchmarkArtifactIdentitySha256 $execution.ArtifactIdentitySha256 -Force
    $report | Add-Member NoteProperty benchmarkArtifactFiles $execution.ArtifactFiles -Force
    $report | Add-Member NoteProperty benchmarkModelPath ([IO.Path]::GetFullPath($modelFile)) -Force
    $report | Add-Member NoteProperty benchmarkModelBytes ([long]$modelInfo.Length) -Force
    $report | Add-Member NoteProperty benchmarkModelSha256 `
        (Get-FileHash -LiteralPath $modelFile -Algorithm SHA256).Hash.ToLowerInvariant() -Force
    $report | ConvertTo-Json -Depth 10 -Compress | Set-Content -LiteralPath $ResultPath -Encoding utf8
}
