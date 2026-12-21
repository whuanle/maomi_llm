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
        [int] $MaximumSeconds
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return
    }
    $result = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $result.durationSeconds = $ElapsedSeconds
    $result.totalElapsedTicks = [long] ($ElapsedSeconds * [TimeSpan]::TicksPerSecond)
    $result.completed = $false
    $result.deadlineExceeded = $true
    $result.terminatedByDeadline = $true
    $result.passed = $false
    $result.passFailReason = "The external ${MaximumSeconds}-second hard deadline terminated the probe."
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

    $startInfo = [Diagnostics.ProcessStartInfo]::new($Executable)
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) {
        $startInfo.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw 'The Native AOT first-frame probe did not start.'
    }
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    $stopwatch = [Diagnostics.Stopwatch]::StartNew()
    $completed = $process.WaitForExit($TimeoutSeconds * 1000)
    if (-not $completed) {
        try {
            $process.Kill($true)
        }
        catch {
            if (-not $process.HasExited) {
                throw
            }
        }
        $process.WaitForExit()
    }
    $stopwatch.Stop()
    $standardOutput = $stdout.GetAwaiter().GetResult()
    $standardError = $stderr.GetAwaiter().GetResult()
    if ($standardOutput.Length -ne 0) {
        [Console]::Out.Write($standardOutput)
    }
    if ($standardError.Length -ne 0) {
        [Console]::Error.Write($standardError)
    }
    if (-not $completed) {
        Complete-TimedOutFirstFrameReport `
            -Path $Report -ElapsedSeconds $stopwatch.Elapsed.TotalSeconds `
            -MaximumSeconds $TimeoutSeconds
        throw "The Native AOT first-frame probe hit the ${TimeoutSeconds}-second hard deadline."
    }
    if ($process.ExitCode -ne 0) {
        throw "Native AOT first-frame probe failed with exit code $($process.ExitCode)."
    }
    if (-not (Test-Path -LiteralPath $Report -PathType Leaf)) {
        throw "Native AOT first-frame report is missing: $Report"
    }
}

function Resolve-ExactRealModelIdentity {
    param([string] $ModelDirectory)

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
    if ($modelLength -ne 12836451 -or
        $modelSha256 -ne 'a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d') {
        throw 'The real-model diagnostic requires the exact yolov8n model.'
    }
    return [ordered]@{
        Path = $modelPath
        Length = $modelLength
        Sha256 = $modelSha256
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
        [int] $TimeoutSeconds
    )

    $modelIdentity = Resolve-ExactRealModelIdentity -ModelDirectory $ModelDirectory
    $timeoutReport = Resolve-PairedTimeoutReportPath -Report $Report
    if (Test-Path -LiteralPath $Report) {
        Remove-Item -LiteralPath $Report -Force
    }
    if (Test-Path -LiteralPath $timeoutReport) {
        Remove-Item -LiteralPath $timeoutReport -Force
    }

    $startInfo = [Diagnostics.ProcessStartInfo]::new($Executable)
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) {
        $startInfo.ArgumentList.Add($argument)
    }
    $commandParts = @($Executable) + @($Arguments)
    $command = ($commandParts | ForEach-Object {
        if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
    }) -join ' '
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        $startedAtLocal = [DateTimeOffset]::Now
        if (-not $process.Start()) {
            throw 'The Native AOT real-model paired benchmark did not start.'
        }
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $stopwatch = [Diagnostics.Stopwatch]::StartNew()
        $completed = $process.WaitForExit($TimeoutSeconds * 1000)
        $lastAliveObservation = $null
        $terminatedByCutoff = $false
        if (-not $completed) {
            $observationAtLocal = [DateTimeOffset]::Now
            $cpuSeconds = 0.0
            $threads = 1
            try {
                $process.Refresh()
                $cpuSeconds = $process.TotalProcessorTime.TotalSeconds
                $threads = $process.Threads.Count
            }
            catch {
            }
            $lastAliveObservation = [ordered]@{
                atLocal = $observationAtLocal.ToString('o')
                elapsedSeconds = $stopwatch.Elapsed.TotalSeconds
                cpuSeconds = $cpuSeconds
                threads = $threads
            }
            try {
                if (-not $process.HasExited) {
                    $process.Kill($true)
                    $terminatedByCutoff = $true
                }
            }
            catch {
                if (-not $process.HasExited) {
                    throw
                }
            }
            $process.WaitForExit()
        }
        $stopwatch.Stop()
        $standardOutput = $stdout.GetAwaiter().GetResult()
        $standardError = $stderr.GetAwaiter().GetResult()
        if ($standardOutput.Length -ne 0) {
            [Console]::Out.Write($standardOutput)
        }
        if ($standardError.Length -ne 0) {
            [Console]::Error.Write($standardError)
        }
        $exitCode = $process.ExitCode
        if (-not $completed) {
            $lastCompletedCodec = $null
            $codecMatches = [regex]::Matches(
                $standardOutput, '(?m)^Measured (?<codec>H264|H265):')
            foreach ($codecMatch in $codecMatches) {
                $lastCompletedCodec = $codecMatch.Groups['codec'].Value
            }
            $confirmedAbsentAtLocal = [DateTimeOffset]::Now
            $status = if ($terminatedByCutoff) {
                'terminated-by-external-hard-cutoff'
            }
            else {
                'exited-after-external-hard-cutoff'
            }
            $timeoutEvidence = [ordered]@{
                schemaVersion = 1
                mode = 'real-model-paired-overhead'
                evidenceKind = 'real-model-diagnostic-timeout'
                runtimeKind = 'ManagedAot'
                passed = $false
                status = $status
                command = $command
                modelPath = $modelIdentity.Path
                modelLength = $modelIdentity.Length
                modelSha256 = $modelIdentity.Sha256
                processId = $process.Id
                startedAtLocal = $startedAtLocal.ToString('o')
                lastAliveObservation = $lastAliveObservation
                confirmedAbsentAtLocal = $confirmedAbsentAtLocal.ToString('o')
                exitCode = $exitCode
                lastCompletedCodec = $lastCompletedCodec
                reportPath = $Report
                reportCreated = [bool] (Test-Path -LiteralPath $Report -PathType Leaf)
                reason = 'The Native AOT real-model paired benchmark exceeded the external ' +
                    "${TimeoutSeconds}-second hard deadline. No performance conclusion is inferred."
                timestampUtc = [DateTimeOffset]::UtcNow.ToString('o')
                elapsedSeconds = $stopwatch.Elapsed.TotalSeconds
                maximumSeconds = $TimeoutSeconds
            }
            Write-PairedTimeoutReport -Path $timeoutReport -Report $timeoutEvidence
            throw "The Native AOT real-model paired benchmark hit the ${TimeoutSeconds}-second hard deadline."
        }
        if ($exitCode -ne 0) {
            throw "Native AOT paired benchmark failed with exit code $exitCode."
        }
        if (-not (Test-Path -LiteralPath $Report -PathType Leaf)) {
            throw "Native AOT paired report is missing: $Report"
        }
    }
    finally {
        $process.Dispose()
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

    if (-not $IsWindows) {
        throw 'Native AOT video evidence is restricted to win-x64 in this task.'
    }
    $aotRoot = Join-Path $repo 'artifacts/yolo-video/aot-build'
    $publish = Join-Path $aotRoot 'publish'
    $artifacts = Join-Path $aotRoot 'obj'
    New-Item -ItemType Directory -Force -Path $aotRoot | Out-Null
    & dotnet publish $project -c Release -r win-x64 `
        -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=native `
        -p:NuGetAudit=false `
        --artifacts-path $artifacts -o $publish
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
        Where-Object { $_ -like 'runtime.win-x64.Microsoft.DotNet.ILCompiler/*' } |
        Sort-Object -Unique)
    if ($ilcLibraries.Count -ne 1) {
        throw 'The Native AOT benchmark assets do not contain one win-x64 ILC version.'
    }
    $env:MAOMI_YOLO_VIDEO_ILC_VERSION = $ilcLibraries[0].Split('/', 2)[1]
    $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET = 'native'
    $exe = Join-Path $publish 'Maomi.LLM.Yolo.Video.Benchmarks.exe'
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
            $result.runtimeKind -ne 'ManagedAot' -or
            $result.runtime.instructionSet -ne 'native') {
            throw "The bounded first-frame report did not meet the Native AOT gate: $report"
        }
        return
    }
    if ($Mode -eq 'RealModelDiagnostic') {
        Invoke-BoundedPairedProcess `
            -Executable $exe -Arguments $benchmarkArguments -ModelDirectory $model `
            -Report $report -TimeoutSeconds $PairedTimeoutSeconds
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
    & $exe @benchmarkArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Native AOT paired benchmark failed with exit code $LASTEXITCODE."
    }
}
finally {
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $previousPackage
    $env:MAOMI_YOLO_VIDEO_SDK_VERSION = $previousSdk
    $env:MAOMI_YOLO_VIDEO_ILC_VERSION = $previousIlc
    $env:MAOMI_YOLO_VIDEO_INSTRUCTION_SET = $previousInstructionSet
}
