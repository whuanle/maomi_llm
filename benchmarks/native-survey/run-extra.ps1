param(
    [Parameter(Mandatory)][string]$Output,
    [string]$Models = 'G:\models\maomi-bench',
    [string[]]$Cases = @(),
    [ValidateRange(30, 86400)][int]$TimeoutSeconds = 10800
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh output directory.' }
if (-not $IsWindows) { throw 'The fixed affinity masks require Windows x64.' }
$root = (New-Item -ItemType Directory -Path $Output).FullName
$project = Join-Path $PSScriptRoot '../Maomi.LLM.ExtraFormatProbe'
dotnet build $project -c Release --artifacts-path (Join-Path $root 'build') -p:NuGetAudit=false -v:q -m:4
if ($LASTEXITCODE) { throw 'Extra-format probe build failed.' }
$dll = (Resolve-Path (Join-Path $root 'build/bin/Maomi.LLM.ExtraFormatProbe/release/Maomi.LLM.ExtraFormatProbe.dll')).Path
. "$PSScriptRoot/../BenchmarkProcess.ps1"
$allCases = @(
    @{kind='jevembed';id='jevembed-kalm-mini-safe';path='jevembed-kalm-mini\model.safetensors';shape='-'},
    @{kind='jevembed';id='jevembed-qwen3-0.6b-safe';path='jevembed-qwen3-0.6b\model.safetensors';shape='-'},
    @{kind='jevos';id='jevos-v4-q4_k_m';path='jevos-v4\jevos-v4-q4_k_m.gguf';shape='-'},
    @{kind='onnx';id='doctr-crnn-mobilenet-v3-small';path='doctr-crnn-mobilenet-v3-small\original.onnx';shape='1x3x32x128'},
    @{kind='onnx';id='ppocrv3-en-original';path='pp-ocrv3-rec-en\original.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv3-en-static';path='pp-ocrv3-rec-en\static-48x320.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv3-zh-original';path='pp-ocrv3-rec-zh\original.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv3-zh-static';path='pp-ocrv3-rec-zh\static-48x320.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv4-det';path='_engine-baseline\pp-ocrv4\ch_PP-OCRv4_det_infer.onnx';shape='1x3x320x320'},
    @{kind='onnx';id='ppocrv4-rec';path='_engine-baseline\pp-ocrv4\ch_PP-OCRv4_rec_infer.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv5-original';path='pp-ocrv5-mobile-rec-onnx\original.onnx';shape='1x3x48x320'},
    @{kind='onnx';id='ppocrv5-static';path='pp-ocrv5-mobile-rec-onnx\static-48x320.onnx';shape='1x3x48x320'}
)
$selected = @(if ($Cases.Count -eq 0) { $allCases } else { $allCases | Where-Object { $_.id -in $Cases } })
$unknown = @($Cases | Where-Object { $_ -notin $allCases.id })
if ($unknown.Count -ne 0) { throw "Unknown cases: $($unknown -join ', ')" }

foreach ($case in $selected) {
    foreach ($lanes in 1,4) {
        $path = Join-Path $Models $case.path
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark asset: $path" }
        $output = Join-Path $root ("{0}-{1}.json" -f $case.id,$lanes)
        $log = Join-Path $root ("{0}-{1}.log" -f $case.id,$lanes)
        Write-Host ("Running {0} ({1} lanes)" -f $case.id,$lanes)
        $execution = Invoke-BenchmarkProcess -FilePath 'dotnet' `
            -ArgumentList @($dll, $case.kind, $case.id, $path, $case.shape, "$lanes") `
            -Environment @{ DOTNET_PROCESSOR_COUNT = "$lanes"; DOTNET_TieredCompilation = '0' } `
            -ArtifactPath $dll -TimeoutSeconds $TimeoutSeconds
        $stdout = $execution.StandardOutput.Trim()
        $stderr = $execution.StandardError.Trim()
        $combined = $stdout
        if ($stderr) { $combined += [Environment]::NewLine + $stderr }
        $combined | Set-Content -LiteralPath $log -Encoding utf8
        if ($execution.ExitCode -eq 0 -and $stdout.StartsWith('{')) {
            $report = $stdout | ConvertFrom-Json
            $required = @('kind', 'id', 'lanes', 'logical', 'loadMs', 'modelLoadMs', 'sessionInitMs',
                'managedHeapPeakBytes', 'firstMs', 'count', 'p50Ms', 'p95Ms', 'p99Ms', 'wallMs', 'cpuMs',
                'allocatedBytes', 'peakWorkingSetBytes', 'privateBytes', 'backend', 'times')
            $missing = @($required | Where-Object { -not $report.PSObject.Properties.Name.Contains($_) })
            if ($missing.Count -ne 0 -or [string]$report.id -ne [string]$case.id -or
                [string]$report.kind -ne [string]$case.kind -or [int]$report.lanes -ne $lanes -or
                [int]$report.logical -ne $lanes -or [int]$report.count -le 0 -or
                [string]$report.backend -ne 'cpu' -or
                [double]$report.modelLoadMs -lt 0 -or [double]$report.sessionInitMs -lt 0 -or
                [Math]::Abs([double]$report.loadMs - [double]$report.modelLoadMs - [double]$report.sessionInitMs) -gt 0.002 -or
                [long]$report.managedHeapPeakBytes -le 0 -or
                @($report.times).Count -ne [int]$report.count) {
                throw "Extra-format result schema mismatch for $($case.id) lanes=$lanes."
            }
            if ($execution.GpuStatus -in 'unavailable','probe_error','no_process_samples' -and
                $null -ne $execution.GpuPeakMiB) {
                throw "GPU metrics are inconsistent for $($case.id) lanes=$lanes."
            }
            $modelInfo = Get-Item -LiteralPath $path
            $report | Add-Member NoteProperty processPeakWorkingSetBytes $execution.PeakWorkingSetBytes
            $report | Add-Member NoteProperty processPeakPrivateBytes $execution.PeakPrivateBytes
            $report | Add-Member NoteProperty processSampledPeakWorkingSetBytes $execution.SampledPeakWorkingSetBytes -Force
            $report | Add-Member NoteProperty processSampledPeakPrivateBytes $execution.SampledPeakPrivateBytes -Force
            $report | Add-Member NoteProperty gpuPeakMiB $execution.GpuPeakMiB -Force
            $report | Add-Member NoteProperty sampledGpuPeakMiB $execution.SampledGpuPeakMiB -Force
            $report | Add-Member NoteProperty gpuProbeStatus $execution.GpuStatus -Force
            $report | Add-Member NoteProperty processWallMs $execution.WallMs
            $report | Add-Member NoteProperty resourceSamples $execution.ResourceSamples
            $report | Add-Member NoteProperty resourceSampleIntervalMs $execution.ResourceSampleIntervalMs
            $report | Add-Member NoteProperty gpuResourceSampleIntervalMs $execution.GpuResourceSampleIntervalMs
            $report | Add-Member NoteProperty benchmarkArtifactIdentitySha256 $execution.ArtifactIdentitySha256
            $report | Add-Member NoteProperty benchmarkArtifactFiles $execution.ArtifactFiles
            $report | Add-Member NoteProperty benchmarkModelPath ([IO.Path]::GetFullPath($path))
            $report | Add-Member NoteProperty benchmarkModelBytes ([long]$modelInfo.Length)
            $report | Add-Member NoteProperty benchmarkModelSha256 `
                (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
            $report | Add-Member NoteProperty schemaVersion 1 -Force
            $report | Add-Member NoteProperty processStartedUtc $execution.StartedUtc -Force
            $report | ConvertTo-Json -Depth 8 -Compress | Set-Content -LiteralPath $output -Encoding utf8
        } else {
            $modelInfo = Get-Item -LiteralPath $path
            [ordered]@{
                schemaVersion = 1;
                kind = $case.kind; id = $case.id; lanes = $lanes; exitCode = $execution.ExitCode;
                error = if ($stderr) { $stderr } else { $stdout }; processPeakWorkingSetBytes = $execution.PeakWorkingSetBytes;
                processPeakPrivateBytes = $execution.PeakPrivateBytes; gpuPeakMiB = $execution.GpuPeakMiB;
                gpuProbeStatus = $execution.GpuStatus; processWallMs = $execution.WallMs;
                processSampledPeakWorkingSetBytes = $execution.SampledPeakWorkingSetBytes;
                processSampledPeakPrivateBytes = $execution.SampledPeakPrivateBytes;
                sampledGpuPeakMiB = $execution.SampledGpuPeakMiB;
                resourceSamples = $execution.ResourceSamples;
                resourceSampleIntervalMs = $execution.ResourceSampleIntervalMs;
                gpuResourceSampleIntervalMs = $execution.GpuResourceSampleIntervalMs;
                benchmarkArtifactIdentitySha256 = $execution.ArtifactIdentitySha256;
                benchmarkArtifactFiles = $execution.ArtifactFiles;
                benchmarkModelPath = [IO.Path]::GetFullPath($path);
                benchmarkModelBytes = [long]$modelInfo.Length;
                benchmarkModelSha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
            } | ConvertTo-Json -Compress | Set-Content -LiteralPath $output -Encoding utf8
            Write-Warning ("{0} lanes={1} failed" -f $case.id,$lanes)
        }
    }
}

$reports = @(Get-ChildItem -LiteralPath $root -Filter '*.json' -File | ForEach-Object {
    Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
})
$expected = 2 * $selected.Count
if ($reports.Count -ne $expected) { throw "Expected $expected reports, got $($reports.Count)." }
$failures = @($reports | Where-Object { $null -ne $_.exitCode })
if ($failures.Count -ne 0) {
    $failed = $failures | ForEach-Object { "{0}/{1}: {2}" -f $_.id,$_.lanes,$_.error }
    throw "Extra-format benchmark failed: $($failed -join '; ')"
}
foreach ($group in $reports | Group-Object id) {
    if (@($group.Group.lanes | Sort-Object) -join ',' -ne '1,4') {
        throw "Incomplete lanes for $($group.Name)."
    }
}
