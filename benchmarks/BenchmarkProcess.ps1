function Get-BenchmarkArtifactIdentity {
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)

    $resolved = (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
        throw "Benchmark artifact is not a file: $resolved"
    }
    $directory = Split-Path $resolved -Parent
    $candidates = [Collections.Generic.List[string]]::new()
    $candidates.Add($resolved)
    if ([IO.Path]::GetExtension($resolved) -ieq '.exe') {
        $managed = [IO.Path]::ChangeExtension($resolved, '.dll')
        if (Test-Path -LiteralPath $managed -PathType Leaf) { $candidates.Add((Resolve-Path $managed).Path) }
    }
    foreach ($pattern in 'Maomi.LLM.Runtime*.dll', 'Sdcb.SimdPaddleOCR*.dll') {
        foreach ($file in @(Get-ChildItem -LiteralPath $directory -Filter $pattern -File -ErrorAction SilentlyContinue)) {
            $candidates.Add($file.FullName)
        }
    }
    $files = @($candidates | Sort-Object -Unique | ForEach-Object {
        $file = Get-Item -LiteralPath $_
        [pscustomobject][ordered]@{
            name = $file.Name
            path = $file.FullName
            bytes = [long]$file.Length
            sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    })
    $canonical = $files | ForEach-Object { "$($_.name):$($_.bytes):$($_.sha256)" } | Sort-Object
    $payload = [Text.Encoding]::UTF8.GetBytes(($canonical -join "`n"))
    [pscustomobject][ordered]@{
        application = $resolved
        sha256 = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($payload)).ToLowerInvariant()
        files = $files
    }
}

function Invoke-BenchmarkProcess {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = (Get-Location).Path,
        [ValidateRange(30, 86400)][int]$TimeoutSeconds = 10800,
        [string]$ExpectedOutputPath,
        [string]$ArtifactPath,
        [hashtable]$Environment = @{}
    )

    if ($ExpectedOutputPath) {
        $ExpectedOutputPath = [IO.Path]::GetFullPath($ExpectedOutputPath)
        if (Test-Path -LiteralPath $ExpectedOutputPath) {
            throw "Benchmark output must not pre-exist: $ExpectedOutputPath"
        }
    }

    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $FilePath
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.WorkingDirectory = [IO.Path]::GetFullPath($WorkingDirectory)
    foreach ($argument in $ArgumentList) { $info.ArgumentList.Add([string]$argument) }
    foreach ($key in $Environment.Keys) { $info.Environment[$key] = [string]$Environment[$key] }

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $info
    $artifactBefore = if ($ArtifactPath) { Get-BenchmarkArtifactIdentity -Path $ArtifactPath } else { $null }
    $gpuProbe = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    $gpuStatus = if ($gpuProbe) { 'available' } else { 'unavailable' }
    $peakGpuMiB = $null
    $peakWorkingSet = 0L
    $peakPrivate = 0L
    $samples = 0
    $gpuSamples = 0
    $startUtc = [DateTime]::UtcNow
    $started = [Diagnostics.Stopwatch]::StartNew()
    $timedOut = $false
    $stdout = $null
    $stderr = $null
    try {
        $process.Start() | Out-Null
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        while (-not $process.HasExited) {
            try {
                $process.Refresh()
                $peakWorkingSet = [Math]::Max($peakWorkingSet, $process.WorkingSet64)
                $peakPrivate = [Math]::Max($peakPrivate, $process.PrivateMemorySize64)
            } catch { }
            if ($gpuProbe -and ($samples % 10) -eq 0) {
                try {
                    $lines = & $gpuProbe.Source --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>$null
                    if ($LASTEXITCODE -ne 0) {
                        $gpuStatus = 'probe_error'
                    } else {
                        foreach ($line in $lines) {
                            $parts = $line -split ','
                            if ($parts.Count -lt 2) { continue }
                            $probePid = 0
                            $used = 0.0
                            if ([int]::TryParse($parts[0].Trim(), [ref]$probePid) -and
                                $probePid -eq $process.Id -and
                                [double]::TryParse($parts[1].Trim(), [ref]$used)) {
                                $peakGpuMiB = if ($null -eq $peakGpuMiB) { $used } else { [Math]::Max($peakGpuMiB, $used) }
                                $gpuStatus = 'sampled'
                            }
                        }
                        $gpuSamples++
                    }
                } catch {
                    $gpuStatus = 'probe_error'
                }
            }
            if ($started.Elapsed.TotalSeconds -ge $TimeoutSeconds) {
                $timedOut = $true
                break
            }
            $samples++
            Start-Sleep -Milliseconds 50
        }
        if ($timedOut) {
            try { $process.Kill($true) } catch {
                if ($IsWindows) { & taskkill /PID $process.Id /T /F *> $null }
            }
            try { $process.WaitForExit(10000) | Out-Null } catch { }
        } else {
            $process.WaitForExit()
        }
        if ($stdout -and $stderr) { [Threading.Tasks.Task]::WaitAll($stdout, $stderr) }
        if ($timedOut) { throw "Benchmark process timed out after $TimeoutSeconds seconds: $FilePath" }
        $artifactAfter = if ($ArtifactPath) { Get-BenchmarkArtifactIdentity -Path $ArtifactPath } else { $null }
        if ($artifactBefore -and $artifactBefore.sha256 -ne $artifactAfter.sha256) {
            throw "Benchmark artifacts changed while the process was running: $ArtifactPath"
        }
        if ($ExpectedOutputPath) {
            if (-not (Test-Path -LiteralPath $ExpectedOutputPath -PathType Leaf)) {
                throw "Benchmark exited without producing $ExpectedOutputPath"
            }
            $written = (Get-Item -LiteralPath $ExpectedOutputPath).LastWriteTimeUtc
            if ($written -lt $startUtc.AddSeconds(-1)) {
                throw "Benchmark output predates this process: $ExpectedOutputPath"
            }
        }
        $started.Stop()
        if ($gpuStatus -eq 'available') { $gpuStatus = 'no_process_samples' }
        $global:LASTEXITCODE = $process.ExitCode
        [pscustomobject][ordered]@{
            ExitCode = $process.ExitCode
            ProcessId = $process.Id
            StartedUtc = $startUtc.ToString('O')
            StandardOutput = $stdout.Result
            StandardError = $stderr.Result
            WallMs = [Math]::Round($started.Elapsed.TotalMilliseconds, 3)
            SampledPeakWorkingSetBytes = $peakWorkingSet
            SampledPeakPrivateBytes = $peakPrivate
            SampledGpuPeakMiB = $peakGpuMiB
            PeakWorkingSetBytes = $peakWorkingSet
            PeakPrivateBytes = $peakPrivate
            GpuPeakMiB = $peakGpuMiB
            GpuStatus = $gpuStatus
            ResourceSamples = $samples
            GpuResourceSamples = $gpuSamples
            ResourceSampleIntervalMs = 50
            GpuResourceSampleIntervalMs = 500
            ArtifactIdentitySha256 = if ($artifactAfter) { $artifactAfter.sha256 } else { $null }
            ArtifactFiles = if ($artifactAfter) { $artifactAfter.files } else { @() }
        }
    } finally {
        $running = $false
        try { $running = -not $process.HasExited } catch { }
        if ($running) {
            try { $process.Kill($true) } catch {
                if ($IsWindows) { & taskkill /PID $process.Id /T /F *> $null }
            }
            try { $process.WaitForExit() } catch { }
        }
        $process.Dispose()
    }
}
