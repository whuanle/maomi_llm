param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Jit', 'Aot')]
    [string] $Runtime,

    [Parameter(Mandatory = $true)]
    [string] $ModelDirectory,

    [Parameter(Mandatory = $true)]
    [string] $ReportPath,

    [ValidateSet('Qualification', 'RealModelDiagnostic', 'RealModelFirstFrame')]
    [string] $Mode = 'Qualification',

    [ValidateRange(1, 180)]
    [int] $ProbeTimeoutSeconds = 180,

    [ValidateRange(1, 300)]
    [int] $PairedTimeoutSeconds = 300
)

$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$project = Join-Path $repo 'benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Maomi.LLM.Yolo.Video.Benchmarks.csproj'
$model = [IO.Path]::GetFullPath($ModelDirectory, $repo)
$report = [IO.Path]::GetFullPath($ReportPath, $repo)
$packageName = 'Maomi.LLM.Runtime.Vision.Video.FFmpeg.0.1.5.nupkg'
$watchdogCleanupGraceMilliseconds = 10000
$runtimeIdentifier = if ($IsWindows) {
    'win-x64'
}
elseif ($IsLinux) {
    'linux-x64'
}
else {
    throw 'Native video evidence requires a Windows or Linux x64 host.'
}

if (-not ('Maomi.Video.Watchdog.ProcessControl' -as [type])) {
    Add-Type -TypeDefinition @'
using System.Diagnostics;
using System.Threading.Tasks;

namespace Maomi.Video.Watchdog;

public static class ProcessControl
{
    public static Task KillTreeAsync(Process process) =>
        Task.Run(() => process.Kill(entireProcessTree: true));
}
'@
}

function Resolve-FrozenPackage {
    if ($env:MAOMI_YOLO_VIDEO_PACKAGE_PATH) {
        $configured = [IO.Path]::GetFullPath($env:MAOMI_YOLO_VIDEO_PACKAGE_PATH, $repo)
        if (-not (Test-Path -LiteralPath $configured -PathType Leaf)) {
            throw "Configured FFmpeg package does not exist: $configured"
        }
        return $configured
    }

    $roots = @(
        $repo,
        (Join-Path (Split-Path $repo -Parent) 'maomi_llm')
    ) | Select-Object -Unique
    foreach ($root in $roots) {
        foreach ($relative in @(
            'artifacts/final-vendor-review',
            'artifacts/vendor-abi-safeguards/package',
            'artifacts/yolo-video'
        )) {
            $candidate = Join-Path $root $relative $packageName
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return [IO.Path]::GetFullPath($candidate)
            }
        }
    }
    throw 'The frozen FFmpeg package was not found. Set MAOMI_YOLO_VIDEO_PACKAGE_PATH.'
}

function Complete-TimedOutFirstFrameReport {
    param(
        [string] $Path,
        [double] $ElapsedSeconds,
        [int] $MaximumSeconds,
        [bool] $DeadlineExceeded,
        [bool] $TerminatedByDeadline,
        [string] $Reason
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return
    }
    $result = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $result.durationSeconds = $ElapsedSeconds
    $result.totalElapsedTicks = [long] ($ElapsedSeconds * [TimeSpan]::TicksPerSecond)
    $result.completed = $false
    $result.deadlineExceeded = $DeadlineExceeded
    $result.terminatedByDeadline = $TerminatedByDeadline
    $result.passed = $false
    $result.passFailReason = $Reason
    $temporary = $Path + '.' + [Guid]::NewGuid().ToString('N') + '.tmp'
    try {
        $result | ConvertTo-Json -Depth 64 | Set-Content -LiteralPath $temporary -Encoding utf8
        Move-Item -LiteralPath $temporary -Destination $Path -Force
    }
    finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Force
        }
    }
}

function Invoke-BoundedFirstFrameProcess {
    param(
        [string] $Executable,
        [string[]] $Arguments,
        [string] $Report,
        [int] $TimeoutSeconds
    )

    $execution = Invoke-WatchdogProcess `
        -Executable $Executable -Arguments $Arguments -TimeoutSeconds $TimeoutSeconds
    if ($execution.StandardOutput.Length -ne 0) {
        [Console]::Out.Write($execution.StandardOutput)
    }
    if ($execution.StandardError.Length -ne 0) {
        [Console]::Error.Write($execution.StandardError)
    }
    if ($execution.TimedOut -or -not $execution.CleanupSucceeded) {
        $reason = if ($execution.TimedOut) {
            "The external ${TimeoutSeconds}-second hard deadline terminated the probe."
        }
        else {
            'The first-frame watchdog could not cleanly recover the process and output pipes.'
        }
        Complete-TimedOutFirstFrameReport `
            -Path $Report -ElapsedSeconds $execution.ElapsedSeconds `
            -MaximumSeconds $TimeoutSeconds -DeadlineExceeded $execution.TimedOut `
            -TerminatedByDeadline ($execution.TimedOut -and $execution.KillAttempted) `
            -Reason $reason
        $details = $execution.WatchdogDiagnostics -join '; '
        throw "The Native AOT first-frame watchdog failed: $reason $details"
    }
    if ($execution.ExitCode -ne 0) {
        throw "Native AOT first-frame probe failed with exit code $($execution.ExitCode)."
    }
    if (-not (Test-Path -LiteralPath $Report -PathType Leaf)) {
        throw "Native AOT first-frame report is missing: $Report"
    }
}

function Resolve-PairedModelIdentity {
    param(
        [string] $ModelDirectory,
        [bool] $RequireExactRealModel
    )

    $metadataPath = Join-Path $ModelDirectory 'meta.json'
    if (-not (Test-Path -LiteralPath $metadataPath -PathType Leaf)) {
        throw "The real-model directory is missing meta.json: $ModelDirectory"
    }
    $metadata = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
    $modelName = [string] $metadata.onnx.name
    if ([string]::IsNullOrWhiteSpace($modelName) -or
        [IO.Path]::GetFileName($modelName) -ne $modelName) {
        throw 'The real-model meta.json ONNX name is not a simple filename.'
    }
    $modelPath = [IO.Path]::GetFullPath((Join-Path $ModelDirectory $modelName))
    if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
        throw "The real-model ONNX file is missing: $modelPath"
    }
    $modelLength = [long] (Get-Item -LiteralPath $modelPath).Length
    $modelSha256 = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($RequireExactRealModel -and ($modelLength -ne 12836451 -or
        $modelSha256 -ne 'a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d')) {
        throw 'The real-model diagnostic requires the exact yolov8n model.'
    }
    return [ordered]@{
        Path = $modelPath
        Length = $modelLength
        Sha256 = $modelSha256
    }
}

function Get-WatchdogRemainingMilliseconds {
    param(
        [Diagnostics.Stopwatch] $Stopwatch,
        [long] $HardLimitMilliseconds
    )

    return [int] [Math]::Max(0, [Math]::Min(
        [int]::MaxValue, $HardLimitMilliseconds - $Stopwatch.ElapsedMilliseconds))
}

function Add-WatchdogDiagnostic {
    param(
        [Collections.Generic.List[string]] $Diagnostics,
        [string] $Message
    )

    $Diagnostics.Add($Message) | Out-Null
}

function Register-WatchdogProcessTree {
    param(
        [int] $RootProcessId,
        [hashtable] $KnownProcesses,
        [Diagnostics.Stopwatch] $Stopwatch,
        [long] $HardLimitMilliseconds,
        [Collections.Generic.List[string]] $Diagnostics
    )

    $remaining = Get-WatchdogRemainingMilliseconds $Stopwatch $HardLimitMilliseconds
    if ($remaining -le 1000) {
        Add-WatchdogDiagnostic $Diagnostics 'Process-tree snapshot skipped: watchdog budget exhausted.'
        return
    }
    try {
        $rows = @(Get-CimInstance Win32_Process `
            -Property ProcessId, ParentProcessId, Name, CreationDate `
            -OperationTimeoutSec 1 -ErrorAction Stop)
    }
    catch {
        Add-WatchdogDiagnostic $Diagnostics ('Process-tree snapshot failed: ' + $_.Exception.Message)
        return
    }

    $rootMember = @($KnownProcesses.Values |
        Where-Object { $_.role -eq 'root' }) | Select-Object -First 1
    $rootRow = @($rows | Where-Object {
        [int] $_.ProcessId -eq $RootProcessId
    }) | Select-Object -First 1
    if ($null -ne $rootMember -and $null -ne $rootRow) {
        $expectedRootStart = [DateTimeOffset]::Parse(
            $rootMember.startedAtUtc).UtcDateTime.Ticks
        $snapshotRootStart = ([DateTime] $rootRow.CreationDate).ToUniversalTime().Ticks
        if ([Math]::Abs($expectedRootStart - $snapshotRootStart) -gt
            [TimeSpan]::TicksPerSecond) {
            Add-WatchdogDiagnostic $Diagnostics `
                'Process-tree snapshot skipped: the root process id was reused.'
            return
        }
    }

    $relatedProcessIds = @($RootProcessId)
    $relatedRows = @{}
    do {
        $previousCount = $relatedProcessIds.Count
        foreach ($row in $rows) {
            if ($relatedProcessIds -contains [int] $row.ParentProcessId -and
                $relatedProcessIds -notcontains [int] $row.ProcessId) {
                if ((Get-WatchdogRemainingMilliseconds $Stopwatch `
                    $HardLimitMilliseconds) -le 0) {
                    Add-WatchdogDiagnostic $Diagnostics `
                        'Process-tree identity validation exceeded the watchdog budget.'
                    return
                }
                $processId = [int] $row.ProcessId
                $candidate = $null
                try {
                    $candidate = [Diagnostics.Process]::GetProcessById($processId)
                    $startedAtUtc = $candidate.StartTime.ToUniversalTime()
                    $snapshotStartedAtUtc = ([DateTime] $row.CreationDate).ToUniversalTime()
                    $identityDeltaTicks = [Math]::Abs(
                        $startedAtUtc.Ticks - $snapshotStartedAtUtc.Ticks)
                    if ($identityDeltaTicks -gt [TimeSpan]::TicksPerSecond) {
                        Add-WatchdogDiagnostic $Diagnostics `
                            "Skipped PID ${processId}: snapshot identity did not match the live process."
                        continue
                    }
                    $relatedProcessIds += $processId
                    $relatedRows[$processId.ToString()] = [ordered]@{
                        Row = $row
                        StartedAtUtc = $startedAtUtc
                    }
                }
                catch [ArgumentException] {
                }
                catch {
                    Add-WatchdogDiagnostic $Diagnostics `
                        ('Process identity validation failed: ' + $_.Exception.Message)
                }
                finally {
                    if ($null -ne $candidate) {
                        $candidate.Dispose()
                    }
                }
            }
        }
    } while ($relatedProcessIds.Count -ne $previousCount)

    foreach ($processId in $relatedProcessIds) {
        if ($processId -eq $RootProcessId) {
            continue
        }
        $identity = $relatedRows[$processId.ToString()]
        if ($null -eq $identity) {
            continue
        }
        $row = $identity.Row
        if ($relatedProcessIds -notcontains $processId) {
            continue
        }
        $startedAtUtc = [DateTimeOffset] $identity.StartedAtUtc
        $key = $processId.ToString() + ':' + $startedAtUtc.Ticks.ToString()
        if ($KnownProcesses.ContainsKey($key)) {
            continue
        }
        $KnownProcesses[$key] = [ordered]@{
            processId = $processId
            parentProcessId = [int] $row.ParentProcessId
            processName = [string] $row.Name
            role = if ($processId -eq $RootProcessId) { 'root' } else { 'descendant' }
            startedAtUtc = $startedAtUtc.ToString('o')
            terminationConfirmed = $false
            confirmedAtUtc = $null
            verificationDiagnostic = $null
        }
    }
}

function Confirm-WatchdogProcessTree {
    param(
        [hashtable] $KnownProcesses,
        [Diagnostics.Stopwatch] $Stopwatch,
        [long] $HardLimitMilliseconds,
        [Collections.Generic.List[string]] $Diagnostics
    )

    foreach ($key in @($KnownProcesses.Keys)) {
        if ((Get-WatchdogRemainingMilliseconds $Stopwatch `
            $HardLimitMilliseconds) -le 0) {
            Add-WatchdogDiagnostic $Diagnostics `
                'Process-tree confirmation exceeded the watchdog budget.'
            return
        }
        $member = $KnownProcesses[$key]
        $processId = [int] $member.processId
        $expectedStart = [DateTimeOffset]::Parse($member.startedAtUtc).UtcDateTime.Ticks
        try {
            $candidate = [Diagnostics.Process]::GetProcessById($processId)
        }
        catch [ArgumentException] {
            $member.terminationConfirmed = $true
            $member.confirmedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
            $member.verificationDiagnostic = $null
            continue
        }
        catch {
            $member.terminationConfirmed = $false
            $member.verificationDiagnostic = 'Process lookup failed: ' + $_.Exception.Message
            continue
        }
        try {
            $actualStart = $candidate.StartTime.ToUniversalTime().Ticks
            $hasExited = $candidate.HasExited
            if ($actualStart -ne $expectedStart) {
                $member.terminationConfirmed = $true
                $member.confirmedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
                $member.verificationDiagnostic = 'The process id was reused after the tracked start time.'
            }
            elseif ($hasExited) {
                $member.terminationConfirmed = $true
                $member.confirmedAtUtc = [DateTimeOffset]::UtcNow.ToString('o')
                $member.verificationDiagnostic = $null
            }
            else {
                $member.terminationConfirmed = $false
                $member.verificationDiagnostic = 'The tracked process identity is still active.'
            }
        }
        catch {
            $member.terminationConfirmed = $false
            $member.verificationDiagnostic = 'Process identity check failed: ' + $_.Exception.Message
        }
        finally {
            $candidate.Dispose()
        }
    }
}

function Invoke-WatchdogTreeKill {
    param(
        [Diagnostics.Process] $Process,
        [Diagnostics.Stopwatch] $Stopwatch,
        [long] $HardLimitMilliseconds,
        [Collections.Generic.List[string]] $Diagnostics
    )

    $remaining = Get-WatchdogRemainingMilliseconds $Stopwatch $HardLimitMilliseconds
    if ($remaining -le 0) {
        Add-WatchdogDiagnostic $Diagnostics 'Tree kill skipped: watchdog budget exhausted.'
        return $false
    }
    try {
        $killTask = [Maomi.Video.Watchdog.ProcessControl]::KillTreeAsync($Process)
        if (-not $killTask.Wait($remaining)) {
            Add-WatchdogDiagnostic $Diagnostics 'Tree kill task exceeded the watchdog budget.'
            return $false
        }
        if ($killTask.IsFaulted) {
            Add-WatchdogDiagnostic $Diagnostics ('Tree kill failed: ' +
                $killTask.Exception.GetBaseException().Message)
            return $false
        }
        return $true
    }
    catch {
        Add-WatchdogDiagnostic $Diagnostics ('Tree kill failed: ' + $_.Exception.Message)
        return $false
    }
}

function Complete-WatchdogOutput {
    param(
        [Threading.Tasks.Task[string]] $StandardOutputTask,
        [Threading.Tasks.Task[string]] $StandardErrorTask,
        [Diagnostics.Stopwatch] $Stopwatch,
        [long] $HardLimitMilliseconds,
        [Collections.Generic.List[string]] $Diagnostics
    )

    $remaining = Get-WatchdogRemainingMilliseconds $Stopwatch $HardLimitMilliseconds
    if ($remaining -le 0) {
        Add-WatchdogDiagnostic $Diagnostics 'Output drain skipped: watchdog budget exhausted.'
        return [pscustomobject]@{ Completed = $false; Output = ''; Error = '' }
    }
    try {
        $tasks = [Threading.Tasks.Task[]] @($StandardOutputTask, $StandardErrorTask)
        $all = [Threading.Tasks.Task]::WhenAll($tasks)
        if (-not $all.Wait($remaining)) {
            Add-WatchdogDiagnostic $Diagnostics 'Output drain exceeded the watchdog budget.'
            return [pscustomobject]@{ Completed = $false; Output = ''; Error = '' }
        }
        return [pscustomobject]@{
            Completed = $true
            Output = $StandardOutputTask.Result
            Error = $StandardErrorTask.Result
        }
    }
    catch {
        Add-WatchdogDiagnostic $Diagnostics ('Output drain failed: ' + $_.Exception.Message)
        return [pscustomobject]@{ Completed = $false; Output = ''; Error = '' }
    }
}

function Invoke-WatchdogProcess {
    param(
        [string] $Executable,
        [string[]] $Arguments,
        [int] $TimeoutSeconds
    )

    $diagnostics = [Collections.Generic.List[string]]::new()
    $knownProcesses = @{}
    $startInfo = [Diagnostics.ProcessStartInfo]::new($Executable)
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) {
        $startInfo.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        $startedAtLocal = [DateTimeOffset]::Now
        if (-not $process.Start()) {
            throw 'The Native AOT benchmark process did not start.'
        }
        $processId = $process.Id
        $processStartedAtUtc = $process.StartTime.ToUniversalTime()
        $rootKey = $processId.ToString() + ':' + $processStartedAtUtc.Ticks.ToString()
        $knownProcesses[$rootKey] = [ordered]@{
            processId = $processId
            parentProcessId = 0
            processName = $process.ProcessName
            role = 'root'
            startedAtUtc = $processStartedAtUtc.ToString('o')
            terminationConfirmed = $false
            confirmedAtUtc = $null
            verificationDiagnostic = $null
        }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $stopwatch = [Diagnostics.Stopwatch]::StartNew()
        $deadlineMilliseconds = [long] $TimeoutSeconds * 1000
        $hardLimitMilliseconds = $deadlineMilliseconds + $watchdogCleanupGraceMilliseconds
        $nextTreeSnapshotMilliseconds = 5000L
        $completed = $false
        $waitFailed = $false
        while (-not $completed) {
            $remaining = $deadlineMilliseconds - $stopwatch.ElapsedMilliseconds
            if ($remaining -le 0) {
                break
            }
            try {
                $completed = $process.WaitForExit([int] [Math]::Min(500, $remaining))
            }
            catch {
                $waitFailed = $true
                Add-WatchdogDiagnostic $diagnostics ('Root wait failed: ' + $_.Exception.Message)
                break
            }
            if (-not $completed -and
                $stopwatch.ElapsedMilliseconds -ge $nextTreeSnapshotMilliseconds) {
                Register-WatchdogProcessTree $processId $knownProcesses $stopwatch `
                    $hardLimitMilliseconds $diagnostics
                $nextTreeSnapshotMilliseconds += 5000L
            }
        }
        $timedOut = -not $completed -and
            $stopwatch.ElapsedMilliseconds -ge $deadlineMilliseconds
        Register-WatchdogProcessTree $processId $knownProcesses $stopwatch `
            $hardLimitMilliseconds $diagnostics

        $lastAliveObservation = $null
        if (-not $completed) {
            $cpuSeconds = $null
            $threads = $null
            $samplingDiagnostic = $null
            try {
                $process.Refresh()
                $cpuSeconds = [double] $process.TotalProcessorTime.TotalSeconds
                $threads = [int] $process.Threads.Count
            }
            catch {
                $cpuSeconds = $null
                $threads = $null
                $samplingDiagnostic = 'Process sample failed: ' + $_.Exception.Message
            }
            $lastAliveObservation = [ordered]@{
                atLocal = [DateTimeOffset]::Now.ToString('o')
                elapsedSeconds = $stopwatch.Elapsed.TotalSeconds
                cpuSeconds = $cpuSeconds
                threads = $threads
                samplingDiagnostic = $samplingDiagnostic
            }
        }

        Confirm-WatchdogProcessTree $knownProcesses $stopwatch `
            $hardLimitMilliseconds $diagnostics
        $killAttempted = $false
        $killCompleted = $true
        $rootMember = $knownProcesses[$rootKey]
        if (-not $completed -and -not $rootMember.terminationConfirmed) {
            $killAttempted = $true
            $killCompleted = Invoke-WatchdogTreeKill $process $stopwatch `
                $hardLimitMilliseconds $diagnostics
        }
        $remaining = Get-WatchdogRemainingMilliseconds $stopwatch $hardLimitMilliseconds
        $rootWaitCompleted = $completed
        if (-not $rootWaitCompleted -and $remaining -gt 0) {
            try {
                $rootWaitCompleted = $process.WaitForExit($remaining)
            }
            catch {
                Add-WatchdogDiagnostic $diagnostics `
                    ('Final root wait failed: ' + $_.Exception.Message)
            }
        }

        Confirm-WatchdogProcessTree $knownProcesses $stopwatch `
            $hardLimitMilliseconds $diagnostics
        foreach ($member in @($knownProcesses.Values |
            Where-Object { -not $_.terminationConfirmed } |
            Sort-Object role, processId)) {
            if ((Get-WatchdogRemainingMilliseconds $stopwatch `
                $hardLimitMilliseconds) -le 0) {
                Add-WatchdogDiagnostic $diagnostics `
                    'Descendant cleanup exceeded the watchdog budget.'
                break
            }
            $candidate = $null
            try {
                $candidate = [Diagnostics.Process]::GetProcessById([int] $member.processId)
                $expectedStart = [DateTimeOffset]::Parse($member.startedAtUtc).UtcDateTime.Ticks
                if ($candidate.StartTime.ToUniversalTime().Ticks -eq $expectedStart) {
                    $killAttempted = $true
                    $descendantKillCompleted = Invoke-WatchdogTreeKill $candidate $stopwatch `
                        $hardLimitMilliseconds $diagnostics
                    $killCompleted = $killCompleted -and $descendantKillCompleted
                }
            }
            catch {
                Add-WatchdogDiagnostic $diagnostics `
                    ('Descendant kill setup failed: ' + $_.Exception.Message)
            }
            finally {
                if ($null -ne $candidate) {
                    $candidate.Dispose()
                }
            }
        }

        $output = Complete-WatchdogOutput $stdoutTask $stderrTask $stopwatch `
            $hardLimitMilliseconds $diagnostics
        Confirm-WatchdogProcessTree $knownProcesses $stopwatch `
            $hardLimitMilliseconds $diagnostics
        $allProcessesAbsent = @($knownProcesses.Values |
            Where-Object { -not $_.terminationConfirmed }).Count -eq 0
        $cleanupSucceeded = -not $waitFailed -and $rootWaitCompleted -and
            $output.Completed -and $allProcessesAbsent
        $exitCode = $null
        if ($rootWaitCompleted) {
            try {
                $exitCode = [int] $process.ExitCode
            }
            catch {
                Add-WatchdogDiagnostic $diagnostics ('Exit-code read failed: ' + $_.Exception.Message)
                $cleanupSucceeded = $false
            }
        }
        if ($null -eq $lastAliveObservation) {
            $lastAliveObservation = [ordered]@{
                atLocal = [DateTimeOffset]::Now.ToString('o')
                elapsedSeconds = $stopwatch.Elapsed.TotalSeconds
                cpuSeconds = $null
                threads = $null
                samplingDiagnostic = 'No live-process sample was required before the process exited.'
            }
        }
        $processTree = @($knownProcesses.Values | Sort-Object role, processId |
            ForEach-Object {
                [ordered]@{
                    processId = [int] $_.processId
                    parentProcessId = [int] $_.parentProcessId
                    processName = [string] $_.processName
                    role = [string] $_.role
                    startedAtUtc = [string] $_.startedAtUtc
                    terminationConfirmed = [bool] $_.terminationConfirmed
                    confirmedAtUtc = $_.confirmedAtUtc
                    verificationDiagnostic = $_.verificationDiagnostic
                }
            })
        return [pscustomobject]@{
            ProcessId = $processId
            StartedAtLocal = $startedAtLocal.ToString('o')
            TimedOut = $timedOut
            ElapsedSeconds = $stopwatch.Elapsed.TotalSeconds
            StandardOutput = [string] $output.Output
            StandardError = [string] $output.Error
            ExitCode = $exitCode
            LastAliveObservation = $lastAliveObservation
            ConfirmedAbsentAtLocal = [DateTimeOffset]::Now.ToString('o')
            ProcessTree = $processTree
            KillAttempted = $killAttempted
            KillCompleted = $killCompleted
            RootWaitCompleted = $rootWaitCompleted
            OutputDrainCompleted = $output.Completed
            CleanupSucceeded = $cleanupSucceeded
            WatchdogDiagnostics = @($diagnostics)
        }
    }
    finally {
        $process.Dispose()
    }
}

function Resolve-PairedTimeoutReportPath {
    param([string] $Report)

    $directory = Split-Path -LiteralPath $Report -Parent
    $baseName = [IO.Path]::GetFileNameWithoutExtension($Report)
    return Join-Path $directory ($baseName + '.timeout.json')
}

function Write-PairedTimeoutReport {
    param(
        [string] $Path,
        [object] $Report
    )

    $directory = Split-Path -LiteralPath $Path -Parent
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }
    $temporary = $Path + '.' + [Guid]::NewGuid().ToString('N') + '.tmp'
    try {
        $Report | ConvertTo-Json -Depth 16 | Set-Content `
            -LiteralPath $temporary -Encoding utf8
        Move-Item -LiteralPath $temporary -Destination $Path -Force
    }
    finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Force
        }
    }
}

function Invoke-BoundedPairedProcess {
    param(
        [string] $Executable,
        [string[]] $Arguments,
        [string] $ModelDirectory,
        [string] $Report,
        [int] $TimeoutSeconds,
        [bool] $RequireExactRealModel
    )

    $modelIdentity = Resolve-PairedModelIdentity `
        -ModelDirectory $ModelDirectory -RequireExactRealModel $RequireExactRealModel
    $timeoutReport = Resolve-PairedTimeoutReportPath -Report $Report
    if (Test-Path -LiteralPath $Report) {
        Remove-Item -LiteralPath $Report -Force
    }
    if (Test-Path -LiteralPath $timeoutReport) {
        Remove-Item -LiteralPath $timeoutReport -Force
    }

    $commandParts = @($Executable) + @($Arguments)
    $command = ($commandParts | ForEach-Object {
        if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
    }) -join ' '
    $execution = Invoke-WatchdogProcess `
        -Executable $Executable -Arguments $Arguments -TimeoutSeconds $TimeoutSeconds
    if ($execution.StandardOutput.Length -ne 0) {
        [Console]::Out.Write($execution.StandardOutput)
    }
    if ($execution.StandardError.Length -ne 0) {
        [Console]::Error.Write($execution.StandardError)
    }
    if ($execution.TimedOut -or -not $execution.CleanupSucceeded) {
        $lastCompletedCodec = $null
        $codecMatches = [regex]::Matches(
            $execution.StandardOutput, '(?m)^Measured (?<codec>H264|H265):')
        foreach ($codecMatch in $codecMatches) {
            $lastCompletedCodec = $codecMatch.Groups['codec'].Value
        }
        $status = if (-not $execution.CleanupSucceeded) {
            if ($execution.TimedOut) {
                'external-hard-cutoff-cleanup-failed'
            }
            else {
                'watchdog-cleanup-failed'
            }
        }
        elseif ($execution.KillAttempted) {
            'terminated-by-external-hard-cutoff'
        }
        else {
            'exited-after-external-hard-cutoff'
        }
        $timeoutEvidence = [ordered]@{
            schemaVersion = 1
            mode = if ($RequireExactRealModel) {
                'real-model-paired-overhead'
            }
            else {
                'paired-overhead'
            }
            evidenceKind = if ($RequireExactRealModel) {
                'real-model-diagnostic-timeout'
            }
            else {
                'frozen-fixture-qualification-timeout'
            }
            runtimeKind = 'ManagedAot'
            passed = $false
            status = $status
            command = $command
            modelPath = $modelIdentity.Path
            modelLength = $modelIdentity.Length
            modelSha256 = $modelIdentity.Sha256
            processId = $execution.ProcessId
            startedAtLocal = $execution.StartedAtLocal
            lastAliveObservation = $execution.LastAliveObservation
            confirmedAbsentAtLocal = $execution.ConfirmedAbsentAtLocal
            exitCode = $execution.ExitCode
            lastCompletedCodec = $lastCompletedCodec
            reportPath = $Report
            reportCreated = [bool] (Test-Path -LiteralPath $Report -PathType Leaf)
            reason = 'The Native AOT paired benchmark did not complete within the bounded ' +
                "${TimeoutSeconds}-second watchdog contract. " +
                ($execution.WatchdogDiagnostics -join '; ')
            timestampUtc = [DateTimeOffset]::UtcNow.ToString('o')
            elapsedSeconds = $execution.ElapsedSeconds
            maximumSeconds = $TimeoutSeconds
            processTree = $execution.ProcessTree
            killAttempted = $execution.KillAttempted
            killCompleted = $execution.KillCompleted
            rootWaitCompleted = $execution.RootWaitCompleted
            outputDrainCompleted = $execution.OutputDrainCompleted
            cleanupSucceeded = $execution.CleanupSucceeded
            watchdogDiagnostics = $execution.WatchdogDiagnostics
        }
        Write-PairedTimeoutReport -Path $timeoutReport -Report $timeoutEvidence
        throw "The Native AOT paired watchdog failed with status $status."
    }
    if ($execution.ExitCode -ne 0) {
        throw "Native AOT paired benchmark failed with exit code $($execution.ExitCode)."
    }
    if (-not (Test-Path -LiteralPath $Report -PathType Leaf)) {
        throw "Native AOT paired report is missing: $Report"
    }
}

if (-not (Test-Path -LiteralPath $model -PathType Container)) {
    throw "Model directory does not exist: $model"
}

$sdkVersion = (& dotnet --version).Trim()
if ($LASTEXITCODE -ne 0 -or -not $sdkVersion) {
    throw 'dotnet --version did not report an SDK version.'
}
$packagePath = Resolve-FrozenPackage
$previousPackage = $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH
$previousSdk = $env:MAOMI_YOLO_VIDEO_SDK_VERSION
$previousIlc = $env:MAOMI_YOLO_VIDEO_ILC_VERSION
$previousInstructionSet = $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET
try {
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $packagePath
    $env:MAOMI_YOLO_VIDEO_SDK_VERSION = $sdkVersion
    $benchmarkArguments = if ($Mode -eq 'RealModelFirstFrame') {
        @(
            '--real-model-first-frame', '--model', $model, '--report', $report,
            '--max-seconds', $ProbeTimeoutSeconds.ToString(
                [Globalization.CultureInfo]::InvariantCulture)
        )
    }
    elseif ($Mode -eq 'RealModelDiagnostic') {
        @('--real-model-paired-overhead', '--model', $model, '--report', $report)
    }
    else {
        @('--paired-overhead', '--model', $model, '--report', $report)
    }
    if ($Runtime -eq 'Jit') {
        $env:MAOMI_YOLO_VIDEO_ILC_VERSION = $null
        $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET = $null
        & dotnet run --project $project -c Release -- @benchmarkArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Managed JIT paired benchmark failed with exit code $LASTEXITCODE."
        }
        return
    }

    $aotRoot = Join-Path $repo "artifacts/yolo-video/aot-build-$runtimeIdentifier"
    $publish = Join-Path $aotRoot 'publish'
    $artifacts = Join-Path $aotRoot 'obj'
    New-Item -ItemType Directory -Force -Path $aotRoot | Out-Null
    $publishArguments = @(
        'publish', $project, '-c', 'Release', '-r', $runtimeIdentifier,
        '-p:PublishAot=true', '-p:IlcInstructionSet=native', '-p:NuGetAudit=false',
        '--artifacts-path', $artifacts, '-o', $publish
    )
    if ($IsWindows) {
        $publishArguments += '-p:OS=Windows_NT'
    }
    else {
        $compiler = if ($env:MAOMI_YOLO_VIDEO_CPP_COMPILER) {
            $env:MAOMI_YOLO_VIDEO_CPP_COMPILER
        }
        else {
            'gcc'
        }
        $publishArguments += "-p:CppCompilerAndLinker=$compiler"
    }
    & dotnet @publishArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Native AOT publish failed with exit code $LASTEXITCODE."
    }

    $assets = Join-Path $artifacts 'obj/Maomi.LLM.Yolo.Video.Benchmarks/project.assets.json'
    if (-not (Test-Path -LiteralPath $assets -PathType Leaf)) {
        throw 'The Native AOT benchmark project.assets.json is missing.'
    }
    $assetJson = Get-Content -LiteralPath $assets -Raw | ConvertFrom-Json
    if ([IO.Path]::GetFullPath($assetJson.project.restore.projectPath) -ne
        [IO.Path]::GetFullPath($project)) {
        throw 'The Native AOT project.assets.json belongs to another project.'
    }
    $ilcLibraries = @($assetJson.libraries.PSObject.Properties.Name |
        Where-Object { $_ -like "runtime.$runtimeIdentifier.Microsoft.DotNet.ILCompiler/*" } |
        Sort-Object -Unique)
    if ($ilcLibraries.Count -ne 1) {
        throw "The Native AOT benchmark assets do not contain one $runtimeIdentifier ILC version."
    }
    $env:MAOMI_YOLO_VIDEO_ILC_VERSION = $ilcLibraries[0].Split('/', 2)[1]
    $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET = 'native'
    $executableName = if ($IsWindows) {
        'Maomi.LLM.Yolo.Video.Benchmarks.exe'
    }
    else {
        'Maomi.LLM.Yolo.Video.Benchmarks'
    }
    $exe = Join-Path $publish $executableName
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw "Native AOT executable is missing: $exe"
    }
    if ($Mode -eq 'RealModelFirstFrame') {
        if (Test-Path -LiteralPath $report) {
            Remove-Item -LiteralPath $report -Force
        }
        Invoke-BoundedFirstFrameProcess `
            -Executable $exe -Arguments $benchmarkArguments -Report $report `
            -TimeoutSeconds $ProbeTimeoutSeconds
        $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
        if (-not $result.completed -or -not $result.passed -or
            $result.mode -ne 'real-model-first-frame' -or
            $result.runtimeKind -ne 'ManagedAot' -or
            $result.model.length -ne 12836451 -or
            $result.model.sha256 -ne 'a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d' -or
            $result.runtime.instructionSet -ne 'native') {
            throw "The bounded first-frame report did not meet the Native AOT gate: $report"
        }
        return
    }
    if ($Mode -eq 'RealModelDiagnostic') {
        Invoke-BoundedPairedProcess `
            -Executable $exe -Arguments $benchmarkArguments -ModelDirectory $model `
            -Report $report -TimeoutSeconds $PairedTimeoutSeconds `
            -RequireExactRealModel $true
        $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
        $runtimeProperties = @($result.runtime.PSObject.Properties.Name)
        $requiredRuntimeProperties = @(
            'instructionSet', 'avx2Supported', 'fmaSupported', 'vectorFloatCount')
        if (-not $result.passed -or
            $result.mode -ne 'real-model-paired-overhead' -or
            $result.runtimeKind -ne 'ManagedAot' -or
            $result.model.length -ne 12836451 -or
            $result.model.sha256 -ne 'a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d' -or
            $result.runtime.instructionSet -ne 'native' -or
            $result.runtime.vectorFloatCount -le 0 -or
            @($requiredRuntimeProperties | Where-Object {
                $runtimeProperties -notcontains $_
            }).Count -ne 0) {
            throw "The bounded paired report did not meet the Native AOT gate: $report"
        }
        return
    }
    Invoke-BoundedPairedProcess `
        -Executable $exe -Arguments $benchmarkArguments -ModelDirectory $model `
        -Report $report -TimeoutSeconds $PairedTimeoutSeconds `
        -RequireExactRealModel $false
    $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    $runtimeProperties = @($result.runtime.PSObject.Properties.Name)
    $requiredRuntimeProperties = @(
        'instructionSet', 'avx2Supported', 'fmaSupported', 'vectorFloatCount')
    if (-not $result.passed -or
        $result.mode -ne 'paired-overhead' -or
        $result.runtimeKind -ne 'ManagedAot' -or
        $result.runtime.instructionSet -ne 'native' -or
        $result.runtime.vectorFloatCount -le 0 -or
        @($requiredRuntimeProperties | Where-Object {
            $runtimeProperties -notcontains $_
        }).Count -ne 0) {
        throw "The bounded qualification report did not meet the Native AOT gate: $report"
    }
}
finally {
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $previousPackage
    $env:MAOMI_YOLO_VIDEO_SDK_VERSION = $previousSdk
    $env:MAOMI_YOLO_VIDEO_ILC_VERSION = $previousIlc
    $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET = $previousInstructionSet
}
