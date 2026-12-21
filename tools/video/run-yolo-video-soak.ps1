param(
    [Parameter(Mandatory = $true)]
    [string] $ModelDirectory,

    [ValidateRange(1, 86400)]
    [int] $DurationSeconds = 600,

    [string] $ReportPath = 'artifacts/yolo-video/soak-10m.json'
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
try {
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $packagePath
    $env:MAOMI_YOLO_VIDEO_SDK_VERSION = $sdkVersion
    & dotnet run --project $project -c Release -- `
        --soak --model $model --duration-seconds $DurationSeconds --report $report
    if ($LASTEXITCODE -ne 0) {
        throw "Managed JIT YOLO video soak failed with exit code $LASTEXITCODE."
    }

    if (-not (Test-Path -LiteralPath $report -PathType Leaf)) {
        throw "The soak report was not created: $report"
    }
    $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    $zeroCounters = @(
        $result.staleDetectFrames,
        $result.terminalRetries,
        $result.leakedHandles,
        $result.falseDeadlineReleases,
        $result.ownershipCapExcesses
    ) | Where-Object { $_ -ne 0 }
    if ($result.runtimeKind -ne 'ManagedJit' -or
        -not $result.passed -or
        [double] $result.durationSeconds -lt $DurationSeconds -or
        $zeroCounters.Count -ne 0) {
        throw "The soak report did not meet the required managed JIT gates: $report"
    }
}
finally {
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $previousPackage
    $env:MAOMI_YOLO_VIDEO_SDK_VERSION = $previousSdk
}
