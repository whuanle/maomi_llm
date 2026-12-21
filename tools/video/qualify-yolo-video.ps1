[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $PackageVersion,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $FrozenPackagePath,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $ModelDirectory,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $RealModelDirectory,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $ApprovedVendorZip,

    [string] $ReportDestination = 'artifacts/yolo-video/qualification',

    [switch] $Preflight,

    [switch] $ValidateReportsOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$workspace = [IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$artifactsRoot = [IO.Path]::GetFullPath((Join-Path $workspace 'artifacts'))
$reportRoot = [IO.Path]::GetFullPath($ReportDestination, $workspace)
$separator = [IO.Path]::DirectorySeparatorChar

function Assert-Qualification
{
    param(
        [Parameter(Mandatory = $true)]
        [bool] $Condition,
        [Parameter(Mandatory = $true)]
        [string] $Message
    )

    if (-not $Condition)
    {
        throw "YOLO video qualification failed: $Message"
    }
}

function Assert-Under
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Root,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    $prefix = $Root.TrimEnd('\', '/') + $separator
    Assert-Qualification ([string]::Equals($Path, $Root, [StringComparison]::OrdinalIgnoreCase) -or
        $Path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) "$Name must stay below $Root."
}

function Invoke-QualificationStep
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Name,
        [Parameter(Mandatory = $true)]
        [scriptblock] $Action
    )

    Write-Host "==> $Name"
    & $Action
    Write-Host "PASS $Name"
}

function Invoke-CommandChecked
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $File,
        [Parameter(Mandatory = $true)]
        [string[]] $Arguments
    )

    & $File @Arguments
    if ($LASTEXITCODE -ne 0)
    {
        throw "Command failed with exit code $LASTEXITCODE`: $File $($Arguments -join ' ')"
    }
}

function Assert-RequiredFile
{
    param([Parameter(Mandatory = $true)][string] $RelativePath)
    $path = Join-Path $workspace $RelativePath
    Assert-Qualification (Test-Path -LiteralPath $path -PathType Leaf) "Required file is missing: $RelativePath"
}

function Assert-RequiredDirectory
{
    param([Parameter(Mandatory = $true)][string] $RelativePath)
    $path = Join-Path $workspace $RelativePath
    Assert-Qualification (Test-Path -LiteralPath $path -PathType Container) "Required directory is missing: $RelativePath"
}

function Resolve-QualificationInputPath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    return [IO.Path]::GetFullPath($Path, $workspace)
}

function Get-QualificationFileIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    $item = Get-Item -LiteralPath $Path
    Assert-Qualification (-not $item.PSIsContainer) "Expected a file: $Path"
    $sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    return [pscustomobject]@{
        Path = [IO.Path]::GetFullPath($Path)
        Length = [long] $item.Length
        Sha256 = $sha256
    }
}

function Get-QualificationModelIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Directory,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-Qualification (Test-Path -LiteralPath $Directory -PathType Container) "$Name directory does not exist: $Directory"
    Assert-Qualification (Test-Path -LiteralPath (Join-Path $Directory 'meta.json') -PathType Leaf) "$Name is missing meta.json."
    Assert-Qualification (Test-Path -LiteralPath (Join-Path $Directory 'labels.txt') -PathType Leaf) "$Name is missing labels.txt."
    $onnx = @(Get-ChildItem -LiteralPath $Directory -File -Filter '*.onnx')
    Assert-Qualification ($onnx.Count -eq 1) "$Name must contain exactly one ONNX file."
    return Get-QualificationFileIdentity -Path $onnx[0].FullName
}

function Assert-ExactKeys
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string[]] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-Qualification ($Value -is [pscustomobject]) "$Name must be a JSON object."
    $actual = @($Value.PSObject.Properties.Name)
    Assert-Qualification ($actual.Count -eq $Expected.Count) "$Name has the wrong number of keys."
    foreach ($key in $Expected)
    {
        Assert-Qualification ($actual -ccontains $key) "$Name is missing the exact key $key."
    }
}

function Assert-Hash
{
    param(
        [Parameter(Mandatory = $true)]
        [AllowEmptyString()]
        [string] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-Qualification ($Value -cmatch '^[0-9a-f]{64}$') "$Name must be a lowercase SHA-256 digest."
}

function Assert-TimestampUtc
{
    param([Parameter(Mandatory = $true)][object] $Value)
    if ($Value -is [string])
    {
        Assert-Qualification ($Value -cmatch '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$') 'Report timestampUtc is not an ISO-8601 UTC value.'
        return
    }
    if ($Value -is [datetime])
    {
        Assert-Qualification ($Value.Kind -eq [DateTimeKind]::Utc) 'Report timestampUtc is not UTC.'
        return
    }
    if ($Value -is [DateTimeOffset])
    {
        Assert-Qualification ($Value.Offset -eq [TimeSpan]::Zero) 'Report timestampUtc is not UTC.'
        return
    }
    throw 'YOLO video qualification failed: Report timestampUtc is not an ISO-8601 UTC value.'
}

function Assert-TimestampValue
{
    param([Parameter(Mandatory = $true)][object] $Value, [Parameter(Mandatory = $true)][string] $Name)
    Assert-Qualification ($Value -is [datetime] -or $Value -is [DateTimeOffset] -or
        ($Value -is [string] -and $Value -cmatch '^\d{4}-\d{2}-\d{2}T')) "$Name is not an ISO-8601 timestamp."
}

function Assert-AlmostEqual
{
    param(
        [Parameter(Mandatory = $true)]
        [double] $Actual,
        [Parameter(Mandatory = $true)]
        [double] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-Qualification (-not [double]::IsNaN($Actual) -and [Math]::Abs($Actual - $Expected) -le 0.0000001) "$Name has an incorrect calculated value."
}

function Get-NearestRankPercentile
{
    param(
        [Parameter(Mandatory = $true)]
        [long[]] $Values,
        [Parameter(Mandatory = $true)]
        [double] $Percentile
    )

    $ordered = @($Values | Sort-Object)
    $index = [int][Math]::Ceiling($Percentile / 100.0 * $ordered.Count) - 1
    return [double] $ordered[$index]
}

function Assert-OwnershipEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Ownership,
        [Parameter(Mandatory = $true)]
        [string] $Name,
        [long] $MaximumOwnedBytes = 33554432,
        [int] $MaximumOwnedFrames = 2
    )

    Assert-ExactKeys -Value $Ownership -Expected @('peakOwnedFrames', 'peakOwnedBytes', 'currentOwnedFrames', 'currentOwnedBytes') -Name "$Name ownership"
    Assert-Qualification ([long] $Ownership.peakOwnedFrames -gt 0 -and
        [long] $Ownership.peakOwnedBytes -gt 0 -and
        [long] $Ownership.peakOwnedFrames -le $MaximumOwnedFrames -and
        [long] $Ownership.peakOwnedBytes -le $MaximumOwnedBytes -and
        [long] $Ownership.peakOwnedFrames -ge [long] $Ownership.currentOwnedFrames -and
        [long] $Ownership.peakOwnedBytes -ge [long] $Ownership.currentOwnedBytes -and
        [long] $Ownership.currentOwnedFrames -eq 0 -and
        [long] $Ownership.currentOwnedBytes -eq 0) "$Name did not release every owned frame and byte."
}

function Assert-WorkingSetEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $WorkingSet,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-ExactKeys -Value $WorkingSet -Expected @('baselineBytes', 'peakBytes', 'endBytes') -Name "$Name workingSet"
    Assert-Qualification ([long] $WorkingSet.baselineBytes -gt 0 -and
        [long] $WorkingSet.peakBytes -ge [long] $WorkingSet.baselineBytes -and
        [long] $WorkingSet.endBytes -gt 0 -and
        [long] $WorkingSet.peakBytes -ge [long] $WorkingSet.endBytes) "$Name working-set evidence is incomplete."
}

function Assert-PhaseEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Phases,
        [Parameter(Mandatory = $true)]
        [int] $ExpectedCount,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-ExactKeys -Value $Phases -Expected @(
        'demuxDecodeTicks',
        'convertTicks',
        'queueWaitAndAgeTicks',
        'borrowedAndPreprocessTicks',
        'inferenceTicks',
        'postprocessTicks'
    ) -Name $Name
    foreach ($property in $Phases.PSObject.Properties.Name)
    {
        $values = @($Phases.$property)
        Assert-Qualification ($values.Count -eq $ExpectedCount) "$Name.$property has the wrong sample count."
        Assert-Qualification (@($values | Where-Object { [long] $_ -lt 0 }).Count -eq 0) "$Name.$property contains a negative duration."
    }
}

function Assert-DirectPhaseEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Phases,
        [Parameter(Mandatory = $true)]
        [int] $ExpectedCount,
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    Assert-ExactKeys -Value $Phases -Expected @('preprocessTicks', 'inferenceTicks', 'postprocessTicks') -Name $Name
    foreach ($property in $Phases.PSObject.Properties.Name)
    {
        $values = @($Phases.$property)
        Assert-Qualification ($values.Count -eq $ExpectedCount) "$Name.$property has the wrong sample count."
        Assert-Qualification (@($values | Where-Object { [long] $_ -lt 0 }).Count -eq 0) "$Name.$property contains a negative duration."
    }
}

function Assert-NoForbiddenProductionTerms
{
    $pattern = 'maomi_ffmpeg|FFmpeg\.AutoGen|CMakeLists\.txt|\bDllImportAttribute\b'
    $arguments = @('-n', $pattern, 'src', 'examples', 'benchmarks', '-g', '!**/bin/**', '-g', '!**/obj/**')
    & rg @arguments
    if ($LASTEXITCODE -eq 0)
    {
        throw 'Forbidden production binding, shim, or self-build reference found.'
    }
    if ($LASTEXITCODE -ne 1)
    {
        throw "rg failed while checking forbidden production terms ($LASTEXITCODE)."
    }
}

function Assert-NoMixedConvenienceContract
{
    $pattern = 'YoloVideoFrameResult.*DetectVideoFileAsync|DetectVideoFileAsync.*YoloVideoFrameResult|YoloVideoStreamJob\([^)]*Epoch|long Epoch,\s*int Attempt'
    & rg -n $pattern src tests examples benchmarks docs
    if ($LASTEXITCODE -eq 0)
    {
        throw 'A frame-only convenience signature or non-frozen Web field was found.'
    }
    if ($LASTEXITCODE -ne 1)
    {
        throw "rg failed while checking frozen contracts ($LASTEXITCODE)."
    }
}

function Assert-ExactStagedAllowlist
{
    $allowed = @(
        'docs/benchmarks/yolo-video-win-x64/README.md',
        'docs/benchmarks/yolo-video-win-x64/jit-paired.json',
        'docs/benchmarks/yolo-video-win-x64/aot-paired.json',
        'docs/benchmarks/yolo-video-win-x64/real-yolov8n-jit-paired.json',
        'docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-timeout.json',
        'docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-first-frame.json',
        'docs/benchmarks/yolo-video-win-x64/real-yolov8n-aot-paired.json',
        'docs/benchmarks/yolo-video-win-x64/jit-contention.json',
        'docs/benchmarks/yolo-video-win-x64/soak-10m.json',
        'docs/models/yolo-video-support.md',
        'docs/superpowers/plans/2026-12-20-yolo-video-support.md',
        'examples/Maomi.LLM.Yolo.Video.QuickStart/README.md',
        'src/Maomi.LLM.Runtime.Vision.Yolo.Media/README.md',
        'tools/video/qualify-yolo-video.ps1'
    )
    $actual = @(& git diff --cached --name-only)
    if ($LASTEXITCODE -ne 0)
    {
        throw "Unable to inspect the staging area ($LASTEXITCODE)."
    }
    Assert-Qualification ($actual.Count -eq $allowed.Count) "Staging area must contain exactly the $($allowed.Count) qualification paths."
    foreach ($path in $actual)
    {
        Assert-Qualification ($allowed -contains $path) "Unrelated staged path is present: $path"
    }
    foreach ($path in $allowed)
    {
        Assert-Qualification ($actual -contains $path) "Required qualification path is not staged: $path"
    }
}

function ConvertFrom-QualificationJson
{
    param([Parameter(Mandatory = $true)][string] $Json)
    try
    {
        return $Json | ConvertFrom-Json -DateKind String
    }
    catch [System.Management.Automation.ParameterBindingException]
    {
        return $Json | ConvertFrom-Json
    }
}

function Read-QualificationReport
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedRuntimeKind
    )

    Assert-Qualification (Test-Path -LiteralPath $Path -PathType Leaf) "Report is missing: $Path"
    $text = Get-Content -Raw -LiteralPath $Path
    $report = ConvertFrom-QualificationJson -Json $text
    Assert-Qualification ($null -ne $report.runtimeKind -and $report.runtimeKind -ceq $ExpectedRuntimeKind) "Report $Path has the wrong runtime kind."
    return $report
}

function Assert-ReportSourceEvidence
{
    param([Parameter(Mandatory = $true)][object] $Source)

    Assert-ExactKeys -Value $Source -Expected @(
        'sourceLockPath',
        'sourceLockLength',
        'sourceLockSha256',
        'vendorManifestPath',
        'vendorManifestLength',
        'vendorManifestSha256',
        'packageId',
        'packageVersion',
        'packagePath',
        'packageLength',
        'packageSha256',
        'ridPayloadLength',
        'ridPayloadSha256'
    ) -Name 'source'
    Assert-Qualification ([IO.Path]::GetFileName([string] $Source.sourceLockPath) -ceq 'ffmpeg-vendor.lock.json') 'Report sourceLockPath has the wrong file name.'
    Assert-Qualification ([long] $Source.sourceLockLength -eq $sourceLockIdentity.Length) 'Report source-lock length does not match the current file.'
    Assert-Qualification ([string] $Source.sourceLockSha256 -ceq $sourceLockIdentity.Sha256) 'Report source-lock hash does not match the current file.'
    Assert-Qualification ([IO.Path]::GetFileName([string] $Source.vendorManifestPath) -ceq 'FFMPEG-VENDOR-MANIFEST.json') 'Report vendorManifestPath has the wrong file name.'
    Assert-Qualification ([long] $Source.vendorManifestLength -eq $vendorManifestIdentity.Length) 'Report vendor-manifest length does not match the current file.'
    Assert-Qualification ([string] $Source.vendorManifestSha256 -ceq $vendorManifestIdentity.Sha256) 'Report vendor-manifest hash does not match the current file.'
    Assert-Qualification ([string] $Source.packageId -ceq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') 'Report packageId is not frozen.'
    Assert-Qualification ([string] $Source.packageVersion -ceq $PackageVersion) 'Report packageVersion is not the requested frozen version.'
    Assert-Qualification ([IO.Path]::GetFullPath([string] $Source.packagePath) -ieq $frozenPackageIdentity.Path) 'Report packagePath is not FrozenPackagePath.'
    Assert-Qualification ([long] $Source.packageLength -eq $frozenPackageIdentity.Length) 'Report package length does not match FrozenPackagePath.'
    Assert-Qualification ([string] $Source.packageSha256 -ceq $frozenPackageIdentity.Sha256) 'Report package hash does not match FrozenPackagePath.'
    Assert-Qualification ([long] $Source.ridPayloadLength -eq 86091776) 'Report RID payload length is not frozen.'
    Assert-Qualification ([string] $Source.ridPayloadSha256 -ceq '0ec0ae4c8665b65ad8e47972370967d965b1e1b4163281e1387af3d4f01021ca') 'Report RID payload hash is not frozen.'
    foreach ($hash in @('sourceLockSha256', 'vendorManifestSha256', 'packageSha256', 'ridPayloadSha256'))
    {
        Assert-Hash -Value ([string] $Source.$hash) -Name "source.$hash"
    }
}

function Assert-ReportRuntimeEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Runtime,
        [Parameter(Mandatory = $true)]
        [string] $RuntimeKind,
        [switch] $RequireEnhanced
    )

    $legacyKeys = @(
        'framework',
        'operatingSystem',
        'architecture',
        'rid',
        'sdkVersion',
        'ilcVersion',
        'cpu',
        'logicalProcessors',
        'dynamicCodeSupported',
        'serverGc',
        'gcConfiguration'
    )
    $enhancedKeys = @(
        'framework',
        'operatingSystem',
        'architecture',
        'rid',
        'sdkVersion',
        'ilcVersion',
        'instructionSet',
        'avx2Supported',
        'fmaSupported',
        'vectorFloatCount',
        'cpu',
        'logicalProcessors',
        'dynamicCodeSupported',
        'serverGc',
        'gcConfiguration'
    )
    $actualKeyCount = @($Runtime.PSObject.Properties.Name).Count
    if ($RequireEnhanced -or $actualKeyCount -eq $enhancedKeys.Count)
    {
        Assert-ExactKeys -Value $Runtime -Expected $enhancedKeys -Name 'runtime'
        $expectedInstructionSet = if ($RuntimeKind -ceq 'ManagedJit') { 'not-applicable-managed-jit' } else { 'native' }
        Assert-Qualification ([string] $Runtime.instructionSet -ceq $expectedInstructionSet) 'Report instruction-set metadata is inconsistent with its runtime kind.'
        Assert-Qualification ([int] $Runtime.vectorFloatCount -gt 0) 'Report Vector<float> width is invalid.'
        if ($RuntimeKind -ceq 'ManagedAot')
        {
            Assert-Qualification ([bool] $Runtime.avx2Supported -eq $true -and [bool] $Runtime.fmaSupported -eq $true -and [int] $Runtime.vectorFloatCount -eq 8) 'Native AOT evidence does not record the required AVX2/FMA/native-vector host proof.'
        }
    }
    else
    {
        Assert-ExactKeys -Value $Runtime -Expected $legacyKeys -Name 'runtime'
    }
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Runtime.framework)) 'Report framework is empty.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Runtime.operatingSystem)) 'Report operating system is empty.'
    Assert-Qualification ([string] $Runtime.architecture -ceq 'X64') 'Report architecture is not X64.'
    Assert-Qualification ([string] $Runtime.rid -ceq 'win-x64') 'Report RID is not win-x64.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Runtime.sdkVersion)) 'Report SDK version is empty.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Runtime.cpu)) 'Report CPU is empty.'
    Assert-Qualification ([int] $Runtime.logicalProcessors -gt 0) 'Report logical processor count is invalid.'
    Assert-Qualification ([bool] $Runtime.dynamicCodeSupported -eq ($RuntimeKind -ceq 'ManagedJit')) 'Report mixes managed JIT and AOT metadata.'
    Assert-Qualification ([bool] $Runtime.serverGc -eq $false) 'Report did not use workstation GC.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Runtime.gcConfiguration)) 'Report GC configuration is empty.'
    if ($RuntimeKind -ceq 'ManagedJit')
    {
        Assert-Qualification ([string] $Runtime.ilcVersion -ceq 'not-applicable-managed-jit') 'Managed JIT report has AOT ILC metadata.'
    }
    else
    {
        Assert-Qualification ([string] $Runtime.ilcVersion -cne 'not-applicable-managed-jit' -and
            -not [string]::IsNullOrWhiteSpace([string] $Runtime.ilcVersion)) 'Managed AOT report is missing the ILC version.'
    }
}

function Assert-ReportModelEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Model,
        [Parameter(Mandatory = $true)]
        [object] $Expected
    )

    Assert-ExactKeys -Value $Model -Expected @('path', 'length', 'sha256') -Name 'model'
    Assert-Qualification ([IO.Path]::GetFullPath([string] $Model.path) -ieq $Expected.Path) 'Report model path does not match the explicit model input.'
    Assert-Qualification ([long] $Model.length -eq $Expected.Length) 'Report model length does not match the explicit model input.'
    Assert-Qualification ([string] $Model.sha256 -ceq $Expected.Sha256) 'Report model hash does not match the explicit model input.'
    Assert-Hash -Value ([string] $Model.sha256) -Name 'model.sha256'
}

function Assert-ReportFixtureEvidence
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Fixture,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedCodec
    )

    Assert-ExactKeys -Value $Fixture -Expected @('codec', 'mediaPath', 'mediaLength', 'mediaSha256', 'manifestLength', 'manifestSha256', 'frameCount') -Name "fixture $ExpectedCodec"
    Assert-Qualification ([string] $Fixture.codec -ceq $ExpectedCodec) "Fixture is not $ExpectedCodec."
    $expected = $fixtureIdentities[$ExpectedCodec]
    Assert-Qualification ([IO.Path]::GetFileName([string] $Fixture.mediaPath) -ceq [IO.Path]::GetFileName($expected.Media.Path)) "Fixture $ExpectedCodec has the wrong media file name."
    Assert-Qualification ([long] $Fixture.mediaLength -eq $expected.Media.Length) "Fixture $ExpectedCodec media length is not frozen."
    Assert-Qualification ([string] $Fixture.mediaSha256 -ceq $expected.Media.Sha256) "Fixture $ExpectedCodec media hash is not frozen."
    Assert-Qualification ([long] $Fixture.manifestLength -eq $expected.Manifest.Length) "Fixture $ExpectedCodec manifest length is not frozen."
    Assert-Qualification ([string] $Fixture.manifestSha256 -ceq $expected.Manifest.Sha256) "Fixture $ExpectedCodec manifest hash is not frozen."
    Assert-Qualification ([int] $Fixture.frameCount -eq 60) "Fixture $ExpectedCodec must contain exactly 60 frames."
    Assert-Hash -Value ([string] $Fixture.mediaSha256) -Name "fixture $ExpectedCodec.mediaSha256"
    Assert-Hash -Value ([string] $Fixture.manifestSha256) -Name "fixture $ExpectedCodec.manifestSha256"
}

function Assert-BenchmarkCommonReport
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Report,
        [Parameter(Mandatory = $true)]
        [string] $RuntimeKind,
        [Parameter(Mandatory = $true)]
        [object] $ExpectedModel,
        [switch] $RequireEnhancedRuntime
    )

    Assert-ExactKeys -Value $Report -Expected @(
        'schemaVersion',
        'mode',
        'evidenceKind',
        'runtimeKind',
        'timestampUtc',
        'source',
        'runtime',
        'model',
        'fixtures',
        'pairedCodecs',
        'contention',
        'workingSet',
        'passed',
        'passFailReason'
    ) -Name 'benchmark report'
    Assert-Qualification ([int] $Report.schemaVersion -eq 1) 'Benchmark report schema is not current.'
    Assert-Qualification ([string] $Report.runtimeKind -ceq $RuntimeKind) "Benchmark report is not $RuntimeKind evidence."
    Assert-TimestampUtc -Value $Report.timestampUtc
    Assert-ReportSourceEvidence -Source $Report.source
    Assert-ReportRuntimeEvidence -Runtime $Report.runtime -RuntimeKind $RuntimeKind -RequireEnhanced:$RequireEnhancedRuntime
    Assert-ReportModelEvidence -Model $Report.model -Expected $ExpectedModel
    Assert-WorkingSetEvidence -WorkingSet $Report.workingSet -Name 'benchmark report'
    Assert-Qualification ([bool] $Report.passed -eq $true) 'Benchmark report did not pass.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Report.passFailReason)) 'Benchmark report has no pass/fail reason.'
}

function Assert-PairedCodecReport
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Codec,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedCodec,
        [Parameter(Mandatory = $true)]
        [string] $RuntimeKind
    )

    Assert-ExactKeys -Value $Codec -Expected @(
        'codec',
        'runtimeKind',
        'pairCount',
        'directSampleCount',
        'publicProcessingTimingField',
        'pairs',
        'directDetectTicks',
        'videoProcessingTicks',
        'videoPhases',
        'directPhases',
        'ownership',
        'directP50Ticks',
        'directP95Ticks',
        'directP99Ticks',
        'videoP50Ticks',
        'videoP95Ticks',
        'videoP99Ticks',
        'overheadPercent',
        'elapsedTicks'
    ) -Name "paired codec $ExpectedCodec"
    Assert-Qualification ([string] $Codec.codec -ceq $ExpectedCodec) "Paired row is not $ExpectedCodec."
    Assert-Qualification ([string] $Codec.runtimeKind -ceq $RuntimeKind) "$ExpectedCodec has the wrong runtime kind."
    Assert-Qualification ([int] $Codec.pairCount -eq 60 -and [int] $Codec.directSampleCount -eq 60) "$ExpectedCodec does not contain exactly 60 direct/video pairs."
    Assert-Qualification ([string] $Codec.publicProcessingTimingField -ceq 'ProcessingDuration') "$ExpectedCodec did not use ProcessingDuration."
    $pairs = @($Codec.pairs)
    $directTicks = @($Codec.directDetectTicks | ForEach-Object { [long] $_ })
    $videoTicks = @($Codec.videoProcessingTicks | ForEach-Object { [long] $_ })
    Assert-Qualification ($pairs.Count -eq 60 -and $directTicks.Count -eq 60 -and $videoTicks.Count -eq 60) "$ExpectedCodec aggregate sample counts are not 60."
    Assert-Qualification (@($directTicks | Where-Object { $_ -le 0 }).Count -eq 0 -and @($videoTicks | Where-Object { $_ -le 0 }).Count -eq 0) "$ExpectedCodec contains a nonpositive timing."
    for ($index = 0; $index -lt 60; $index++)
    {
        $pair = $pairs[$index]
        Assert-ExactKeys -Value $pair -Expected @('pairNumber', 'directFrameNumber', 'videoFrameNumber', 'executionOrder', 'directDetectTicks', 'videoProcessingTicks') -Name "$ExpectedCodec pair $index"
        $expectedOrder = if ($index % 2 -eq 0) { 'DirectFirst' } else { 'VideoFirst' }
        Assert-Qualification ([int] $pair.pairNumber -eq $index -and [int] $pair.directFrameNumber -eq $index -and [int] $pair.videoFrameNumber -eq $index) "$ExpectedCodec pair $index is out of frame order."
        Assert-Qualification ([string] $pair.executionOrder -ceq $expectedOrder) "$ExpectedCodec pair $index has the wrong execution order."
        Assert-Qualification ([long] $pair.directDetectTicks -eq $directTicks[$index] -and [long] $pair.videoProcessingTicks -eq $videoTicks[$index]) "$ExpectedCodec pair $index disagrees with aggregate timing arrays."
    }
    Assert-PhaseEvidence -Phases $Codec.videoPhases -ExpectedCount 60 -Name "$ExpectedCodec videoPhases"
    Assert-DirectPhaseEvidence -Phases $Codec.directPhases -ExpectedCount 60 -Name "$ExpectedCodec directPhases"
    Assert-OwnershipEvidence -Ownership $Codec.ownership -Name "$ExpectedCodec paired run"
    foreach ($percentile in @(50, 95, 99))
    {
        Assert-AlmostEqual -Actual ([double] $Codec."directP${percentile}Ticks") -Expected (Get-NearestRankPercentile -Values $directTicks -Percentile $percentile) -Name "$ExpectedCodec direct P$percentile"
        Assert-AlmostEqual -Actual ([double] $Codec."videoP${percentile}Ticks") -Expected (Get-NearestRankPercentile -Values $videoTicks -Percentile $percentile) -Name "$ExpectedCodec video P$percentile"
    }
    [long] $directTotal = 0
    [long] $videoTotal = 0
    foreach ($value in $directTicks) { $directTotal += $value }
    foreach ($value in $videoTicks) { $videoTotal += $value }
    Assert-Qualification ($directTotal -gt 0) "$ExpectedCodec direct timing sum is not positive."
    $calculatedOverhead = 100.0 * ($videoTotal / [double] $directTotal - 1.0)
    Assert-AlmostEqual -Actual ([double] $Codec.overheadPercent) -Expected $calculatedOverhead -Name "$ExpectedCodec overhead"
    Assert-Qualification ([double] $Codec.overheadPercent -le 20) "$ExpectedCodec exceeded the 20% video pipeline gate."
    Assert-Qualification ([long] $Codec.elapsedTicks -gt 0) "$ExpectedCodec elapsed ticks are invalid."
}

function Assert-PairedReportCore
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Report,
        [Parameter(Mandatory = $true)]
        [string] $RuntimeKind,
        [Parameter(Mandatory = $true)]
        [string] $Mode,
        [Parameter(Mandatory = $true)]
        [string] $EvidenceKind,
        [Parameter(Mandatory = $true)]
        [object] $ExpectedModel,
        [switch] $RequireEnhancedRuntime
    )

    Assert-BenchmarkCommonReport -Report $Report -RuntimeKind $RuntimeKind -ExpectedModel $ExpectedModel -RequireEnhancedRuntime:$RequireEnhancedRuntime
    Assert-Qualification ([string] $Report.mode -ceq $Mode) 'Paired report has the wrong benchmark mode.'
    Assert-Qualification ([string] $Report.evidenceKind -ceq $EvidenceKind) 'Paired report has the wrong evidence kind.'
    $fixtures = @($Report.fixtures)
    Assert-Qualification ($fixtures.Count -eq 2) 'Paired report must contain exactly H.264 and H.265 fixture evidence.'
    Assert-ReportFixtureEvidence -Fixture $fixtures[0] -ExpectedCodec 'H264'
    Assert-ReportFixtureEvidence -Fixture $fixtures[1] -ExpectedCodec 'H265'
    $codecs = @($Report.pairedCodecs)
    Assert-Qualification ($codecs.Count -eq 2) 'Paired report must contain exactly H.264 and H.265 rows.'
    Assert-PairedCodecReport -Codec $codecs[0] -ExpectedCodec 'H264' -RuntimeKind $RuntimeKind
    Assert-PairedCodecReport -Codec $codecs[1] -ExpectedCodec 'H265' -RuntimeKind $RuntimeKind
    Assert-Qualification (@($Report.contention).Count -eq 0) 'Paired report contains contention rows.'
    Assert-Qualification ([bool] $Report.passed -eq (@($codecs | Where-Object { [double] $_.overheadPercent -le 20 }).Count -eq 2)) 'Paired pass flag does not agree with both 20% gates.'
}

function Assert-PairedReport
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Report,
        [Parameter(Mandatory = $true)]
        [string] $RuntimeKind
    )

    Assert-PairedReportCore -Report $Report -RuntimeKind $RuntimeKind -Mode 'paired-overhead' -EvidenceKind 'frozen-fixture-qualification' -ExpectedModel $fixtureModelIdentity
}

function Assert-RealPairedReport
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Report,
        [ValidateSet('ManagedJit', 'ManagedAot')]
        [string] $RuntimeKind = 'ManagedJit'
    )

    Assert-PairedReportCore -Report $Report -RuntimeKind $RuntimeKind -Mode 'real-model-paired-overhead' -EvidenceKind 'diagnostic-direct-video-parity' -ExpectedModel $realModelIdentity -RequireEnhancedRuntime:($RuntimeKind -ceq 'ManagedAot')
}

function Assert-RealAotTimeoutDiagnostic
{
    param([Parameter(Mandatory = $true)][object] $Report)

    Assert-ExactKeys -Value $Report -Expected @(
        'schemaVersion',
        'mode',
        'evidenceKind',
        'runtimeKind',
        'passed',
        'status',
        'command',
        'modelPath',
        'modelLength',
        'modelSha256',
        'processId',
        'startedAtLocal',
        'lastAliveObservation',
        'confirmedAbsentAtLocal',
        'exitCode',
        'lastCompletedCodec',
        'reportPath',
        'reportCreated',
        'reason'
    ) -Name 'real Native AOT timeout diagnostic'
    Assert-Qualification ([int] $Report.schemaVersion -eq 1 -and [string] $Report.mode -ceq 'real-model-paired-overhead' -and [string] $Report.evidenceKind -ceq 'real-model-diagnostic-timeout') 'Real Native AOT diagnostic has the wrong identity.'
    Assert-Qualification ([string] $Report.runtimeKind -ceq 'ManagedAot' -and [bool] $Report.passed -eq $false -and [string] $Report.status -ceq 'terminated-by-external-hard-cutoff') 'Real Native AOT diagnostic is not a retained failed timeout.'
    Assert-Qualification ([string] $Report.command -cmatch 'run-yolo-video-benchmark\.ps1.*-Runtime Aot.*-Mode RealModelDiagnostic') 'Real Native AOT diagnostic command is not the real-model AOT command.'
    Assert-Qualification ([IO.Path]::GetFullPath([string] $Report.modelPath) -ieq [IO.Path]::GetDirectoryName($realModelIdentity.Path)) 'Real Native AOT diagnostic model directory is wrong.'
    Assert-Qualification ([long] $Report.modelLength -eq $realModelIdentity.Length -and [string] $Report.modelSha256 -ceq $realModelIdentity.Sha256) 'Real Native AOT diagnostic model identity is wrong.'
    Assert-Qualification ([int] $Report.processId -gt 0 -and [int] $Report.exitCode -eq -1) 'Real Native AOT diagnostic process evidence is incomplete.'
    Assert-TimestampValue -Value $Report.startedAtLocal -Name 'real Native AOT startedAtLocal'
    Assert-TimestampValue -Value $Report.confirmedAbsentAtLocal -Name 'real Native AOT confirmedAbsentAtLocal'
    Assert-ExactKeys -Value $Report.lastAliveObservation -Expected @('atLocal', 'elapsedSeconds', 'cpuSeconds', 'threads') -Name 'real Native AOT lastAliveObservation'
    Assert-TimestampValue -Value $Report.lastAliveObservation.atLocal -Name 'real Native AOT lastAliveObservation.atLocal'
    Assert-Qualification ([double] $Report.lastAliveObservation.elapsedSeconds -gt 0 -and [double] $Report.lastAliveObservation.cpuSeconds -gt 0 -and [int] $Report.lastAliveObservation.threads -gt 0) 'Real Native AOT diagnostic last observation is invalid.'
    Assert-Qualification ($null -eq $Report.lastCompletedCodec) 'Real Native AOT timeout unexpectedly claims a completed codec.'
    Assert-Qualification ([string] $Report.reportPath -ceq 'artifacts/yolo-video/real-yolov8n-aot-paired.json' -and [bool] $Report.reportCreated -eq $false) 'Real Native AOT timeout unexpectedly claims report output.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Report.reason)) 'Real Native AOT diagnostic has no reason.'
    Assert-Hash -Value ([string] $Report.modelSha256) -Name 'real AOT timeout modelSha256'
}

function Assert-RealAotFirstFrameReport
{
    param([Parameter(Mandatory = $true)][object] $Report)

    Assert-ExactKeys -Value $Report -Expected @(
        'schemaVersion',
        'mode',
        'evidenceKind',
        'runtimeKind',
        'timestampUtc',
        'maximumSeconds',
        'source',
        'runtime',
        'model',
        'fixtures',
        'modelLoadTicks',
        'sourceOpenTicks',
        'connectedAfterSourceOpenTicks',
        'firstDetectionAfterConnectedTicks',
        'publicProcessingTicks',
        'totalElapsedTicks',
        'durationSeconds',
        'frameSequenceNumber',
        'boxCount',
        'videoPhases',
        'ownership',
        'workingSet',
        'lastCompletedPhase',
        'activePhase',
        'completed',
        'deadlineExceeded',
        'terminatedByDeadline',
        'passed',
        'passFailReason'
    ) -Name 'real Native AOT first-frame report'
    Assert-Qualification ([int] $Report.schemaVersion -eq 1 -and [string] $Report.mode -ceq 'real-model-first-frame' -and [string] $Report.evidenceKind -ceq 'real-model-h264-first-frame') 'Real Native AOT first-frame report has the wrong identity.'
    Assert-Qualification ([string] $Report.runtimeKind -ceq 'ManagedAot') 'Real Native AOT first-frame report has the wrong runtime kind.'
    Assert-TimestampUtc -Value $Report.timestampUtc
    Assert-ReportSourceEvidence -Source $Report.source
    Assert-ReportRuntimeEvidence -Runtime $Report.runtime -RuntimeKind 'ManagedAot' -RequireEnhanced
    Assert-ReportModelEvidence -Model $Report.model -Expected $realModelIdentity
    $fixtures = @($Report.fixtures)
    Assert-Qualification ($fixtures.Count -eq 1) 'Real Native AOT first-frame report must bind one H.264 fixture.'
    Assert-ReportFixtureEvidence -Fixture $fixtures[0] -ExpectedCodec 'H264'
    Assert-Qualification ([int] $Report.maximumSeconds -eq 180) 'Real Native AOT first-frame probe did not use the 180-second bound.'
    foreach ($field in @('modelLoadTicks', 'sourceOpenTicks', 'connectedAfterSourceOpenTicks', 'firstDetectionAfterConnectedTicks', 'publicProcessingTicks', 'totalElapsedTicks'))
    {
        Assert-Qualification ([long] $Report.$field -gt 0) "Real Native AOT first-frame report has no positive $field."
    }
    Assert-Qualification ([long] $Report.totalElapsedTicks -ge [long] $Report.modelLoadTicks -and
        [long] $Report.totalElapsedTicks -ge [long] $Report.sourceOpenTicks -and
        [long] $Report.totalElapsedTicks -ge [long] $Report.connectedAfterSourceOpenTicks -and
        [long] $Report.totalElapsedTicks -ge [long] $Report.firstDetectionAfterConnectedTicks -and
        [long] $Report.totalElapsedTicks -ge [long] $Report.publicProcessingTicks) 'Real Native AOT first-frame total elapsed timing is inconsistent.'
    Assert-Qualification ([long] $Report.firstDetectionAfterConnectedTicks -lt 10000000) 'Real Native AOT first detection did not complete below one second.'
    Assert-AlmostEqual -Actual ([double] $Report.durationSeconds) -Expected ([double] $Report.totalElapsedTicks / 10000000.0) -Name 'real Native AOT first-frame duration'
    Assert-Qualification ([long] $Report.frameSequenceNumber -eq 1 -and [int] $Report.boxCount -ge 0) 'Real Native AOT first-frame result identity is invalid.'
    Assert-PhaseEvidence -Phases $Report.videoPhases -ExpectedCount 1 -Name 'real Native AOT first-frame videoPhases'
    Assert-OwnershipEvidence -Ownership $Report.ownership -Name 'real Native AOT first-frame'
    Assert-WorkingSetEvidence -WorkingSet $Report.workingSet -Name 'real Native AOT first-frame'
    Assert-Qualification ([string] $Report.lastCompletedPhase -ceq 'first-detection' -and $null -eq $Report.activePhase) 'Real Native AOT first-frame phase completion is invalid.'
    Assert-Qualification ([bool] $Report.completed -eq $true -and [bool] $Report.deadlineExceeded -eq $false -and [bool] $Report.terminatedByDeadline -eq $false -and [bool] $Report.passed -eq $true) 'Real Native AOT first-frame probe did not pass within its deadline.'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Report.passFailReason)) 'Real Native AOT first-frame report has no pass/fail reason.'
}

function Assert-ContentionReport
{
    param([Parameter(Mandatory = $true)][object] $Report)

    Assert-BenchmarkCommonReport -Report $Report -RuntimeKind 'ManagedJit' -ExpectedModel $fixtureModelIdentity
    Assert-Qualification ([string] $Report.mode -ceq 'contention') 'Contention report has the wrong mode.'
    Assert-Qualification ([string] $Report.evidenceKind -ceq 'frozen-fixture-contention') 'Contention report has the wrong evidence kind.'
    $fixtures = @($Report.fixtures)
    Assert-Qualification ($fixtures.Count -eq 1) 'Contention report must contain one H.264 fixture.'
    Assert-ReportFixtureEvidence -Fixture $fixtures[0] -ExpectedCodec 'H264'
    Assert-Qualification (@($Report.pairedCodecs).Count -eq 0) 'Contention report contains paired rows.'
    $rows = @($Report.contention)
    Assert-Qualification ($rows.Count -eq 3) 'Contention report must contain exactly three rows.'
    $expectedStreams = @(1, 2, 4)
    $expectedFrames = @(60, 120, 240)
    for ($index = 0; $index -lt 3; $index++)
    {
        $row = $rows[$index]
        Assert-ExactKeys -Value $row -Expected @('codec', 'runtimeKind', 'streamCount', 'framesPerStream', 'totalProcessedFrames', 'directSampleCount', 'elapsedTicks', 'throughputFramesPerSecond', 'videoPhases', 'ownership') -Name "contention row $index"
        Assert-Qualification ([string] $row.codec -ceq 'H264' -and [string] $row.runtimeKind -ceq 'ManagedJit') "Contention row $index has the wrong runtime or codec."
        Assert-Qualification ([int] $row.streamCount -eq $expectedStreams[$index]) "Contention row $index has the wrong stream count."
        Assert-Qualification ([int] $row.framesPerStream -eq 60 -and [int] $row.totalProcessedFrames -eq $expectedFrames[$index] -and [int] $row.directSampleCount -eq 0) "Contention row $index violates the exact frame gate."
        Assert-Qualification ([long] $row.elapsedTicks -gt 0) "Contention row $index elapsed ticks are invalid."
        $expectedThroughput = $expectedFrames[$index] / ([double] $row.elapsedTicks / 10000000.0)
        Assert-AlmostEqual -Actual ([double] $row.throughputFramesPerSecond) -Expected $expectedThroughput -Name "contention row $index throughput"
        Assert-PhaseEvidence -Phases $row.videoPhases -ExpectedCount $expectedFrames[$index] -Name "contention row $index videoPhases"
        Assert-OwnershipEvidence -Ownership $row.ownership -Name "contention row $index" `
            -MaximumOwnedBytes (33554432L * $expectedStreams[$index]) `
            -MaximumOwnedFrames (2 * $expectedStreams[$index])
    }
}

function Assert-SoakReport
{
    param([Parameter(Mandatory = $true)][object] $Report)

    Assert-ExactKeys -Value $Report -Expected @(
        'schemaVersion',
        'mode',
        'evidenceKind',
        'runtimeKind',
        'timestampUtc',
        'requestedDurationSeconds',
        'durationSeconds',
        'source',
        'runtime',
        'model',
        'fixtures',
        'referencePasses',
        'completedPasses',
        'freshSourceOpens',
        'freshSessionOpens',
        'framesProcessed',
        'frameResultsCompared',
        'nativeHandlesChecked',
        'maximumQueuedFrames',
        'maximumOwnedFrames',
        'maximumOwnedBytes',
        'ownership',
        'staleDetectFrames',
        'terminalRetries',
        'leakedHandles',
        'falseDeadlineReleases',
        'ownershipCapExcesses',
        'workingSet',
        'passed',
        'passFailReason'
    ) -Name 'soak report'
    Assert-Qualification ([int] $Report.schemaVersion -eq 1 -and [string] $Report.mode -ceq 'soak' -and [string] $Report.evidenceKind -ceq 'real-model-h264-soak') 'Soak schema, mode, and evidence kind are not exact.'
    Assert-Qualification ([string] $Report.runtimeKind -ceq 'ManagedJit') 'Soak report is not ManagedJit evidence.'
    Assert-TimestampUtc -Value $Report.timestampUtc
    Assert-ReportSourceEvidence -Source $Report.source
    Assert-ReportRuntimeEvidence -Runtime $Report.runtime -RuntimeKind 'ManagedJit'
    Assert-ReportModelEvidence -Model $Report.model -Expected $realModelIdentity
    $fixtures = @($Report.fixtures)
    Assert-Qualification ($fixtures.Count -eq 1) 'Soak must contain exactly one H.264 fixture.'
    Assert-ReportFixtureEvidence -Fixture $fixtures[0] -ExpectedCodec 'H264'
    Assert-Qualification ([int] $Report.requestedDurationSeconds -eq 600) 'The qualification soak did not request exactly 600 seconds.'
    Assert-Qualification ($Report.durationSeconds -ge 600) 'The qualification soak did not run for ten real minutes.'
    Assert-Qualification ([double] $Report.durationSeconds -ge [int] $Report.requestedDurationSeconds) 'The qualification soak duration is shorter than requested.'
    Assert-Qualification ([int] $Report.referencePasses -eq 1 -and [int] $Report.completedPasses -gt 0) 'Soak pass counts are invalid.'
    $totalPasses = [long] $Report.referencePasses + [long] $Report.completedPasses
    Assert-Qualification ([long] $Report.freshSourceOpens -eq $totalPasses -and [long] $Report.freshSessionOpens -eq $totalPasses) 'Every soak pass did not use a fresh source and one-shot session.'
    $expectedFrames = [long] $Report.completedPasses * 60
    Assert-Qualification ([long] $Report.framesProcessed -eq $expectedFrames -and [long] $Report.frameResultsCompared -eq $expectedFrames) 'The soak did not compare every measured frame exactly once.'
    Assert-Qualification ([int] $Report.nativeHandlesChecked -eq ($totalPasses * 5)) 'The soak did not check every native attempt handle.'
    Assert-Qualification ([int] $Report.maximumQueuedFrames -gt 0 -and [int] $Report.maximumOwnedFrames -eq ([int] $Report.maximumQueuedFrames + 1) -and [long] $Report.maximumOwnedBytes -gt 0) 'The soak ownership caps are invalid.'
    Assert-OwnershipEvidence -Ownership $Report.ownership -Name 'soak' -MaximumOwnedBytes ([long] $Report.maximumOwnedBytes) -MaximumOwnedFrames ([int] $Report.maximumOwnedFrames)
    Assert-Qualification ($Report.passed -eq $true) 'The qualification soak did not pass.'
    foreach ($field in @('staleDetectFrames', 'terminalRetries', 'leakedHandles', 'falseDeadlineReleases', 'ownershipCapExcesses'))
    {
        Assert-Qualification ($Report.$field -eq 0) "Soak report has nonzero $field."
    }
    Assert-WorkingSetEvidence -WorkingSet $Report.workingSet -Name 'soak report'
    Assert-Qualification (-not [string]::IsNullOrWhiteSpace([string] $Report.passFailReason)) 'Soak report has no pass/fail reason.'
}

function Assert-QualificationText
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Content,
        [Parameter(Mandatory = $true)]
        [string] $Fragment,
        [Parameter(Mandatory = $true)]
        [string] $Description
    )

    Assert-Qualification ($Content.Contains($Fragment, [StringComparison]::Ordinal)) "Qualification README is missing $Description."
}

function Assert-QualificationReadme
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [object] $Jit,
        [Parameter(Mandatory = $true)]
        [object] $Aot,
        [Parameter(Mandatory = $true)]
        [object] $RealJit,
        [Parameter(Mandatory = $true)]
        [object] $RealAotFirstFrame,
        [Parameter(Mandatory = $true)]
        [object] $RealAot,
        [Parameter(Mandatory = $true)]
        [object] $Contention,
        [Parameter(Mandatory = $true)]
        [object] $Soak,
        [Parameter(Mandatory = $true)]
        [object] $RealAotTimeout,
        [Parameter(Mandatory = $true)]
        [hashtable] $EvidenceIdentities
    )

    Assert-Qualification (Test-Path -LiteralPath $Path -PathType Leaf) 'Qualification README is missing.'
    $content = Get-Content -Raw -LiteralPath $Path
    foreach ($fragment in @(
        "Maomi.LLM.Runtime.Vision.Video.FFmpeg.$PackageVersion",
        $frozenPackageIdentity.Sha256,
        $sourceLockIdentity.Sha256,
        $vendorManifestIdentity.Sha256,
        $fixtureModelIdentity.Sha256,
        $realModelIdentity.Sha256,
        $fixtureIdentities['H264'].Media.Sha256,
        $fixtureIdentities['H264'].Manifest.Sha256,
        $fixtureIdentities['H265'].Media.Sha256,
        $fixtureIdentities['H265'].Manifest.Sha256,
        '60 pairs per codec',
        'Managed JIT',
        'Managed AOT',
        'isolated package/AOT consumer',
        'Web Native AOT',
        'AVX2',
        'FMA',
        '-p:IlcInstructionSet=native',
        'terminated-by-external-hard-cutoff',
        'real-model Native AOT',
        'Linux',
        'macOS',
        'ARM',
        '32-bit',
        'hardware decode'
    ))
    {
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the required marker '$fragment'"
    }
    $invariant = [Globalization.CultureInfo]::InvariantCulture
    foreach ($codec in @($Jit.pairedCodecs))
    {
        $fragment = ([double] $codec.overheadPercent).ToString('0.000', $invariant) + '%'
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the JIT $($codec.codec) overhead $fragment"
    }
    foreach ($codec in @($Aot.pairedCodecs))
    {
        $fragment = ([double] $codec.overheadPercent).ToString('0.000', $invariant) + '%'
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the AOT $($codec.codec) overhead $fragment"
    }
    foreach ($codec in @($RealJit.pairedCodecs))
    {
        $fragment = ([double] $codec.overheadPercent).ToString('0.000', $invariant) + '%'
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the real-model JIT $($codec.codec) overhead $fragment"
    }
    foreach ($codec in @($RealAot.pairedCodecs))
    {
        $fragment = ([double] $codec.overheadPercent).ToString('0.000', $invariant) + '%'
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the real-model AOT $($codec.codec) overhead $fragment"
    }
    foreach ($row in @($Contention.contention))
    {
        $fragment = ([double] $row.throughputFramesPerSecond).ToString('0.000', $invariant)
        Assert-QualificationText -Content $content -Fragment $fragment -Description "the $($row.streamCount)-stream contention throughput"
    }
    Assert-QualificationText -Content $content -Fragment ([int] $Soak.requestedDurationSeconds).ToString($invariant) -Description 'the requested soak seconds'
    Assert-QualificationText -Content $content -Fragment ([double] $RealAotFirstFrame.durationSeconds).ToString('0.0000000', $invariant) -Description 'the bounded real-model AOT first-frame duration'
    Assert-QualificationText -Content $content -Fragment ([long] $RealAotFirstFrame.firstDetectionAfterConnectedTicks).ToString($invariant) -Description 'the bounded real-model AOT first-detection ticks'
    Assert-QualificationText -Content $content -Fragment ([string] $RealAotTimeout.status) -Description 'the retained real-model AOT timeout status'
    foreach ($entry in $EvidenceIdentities.GetEnumerator())
    {
        Assert-QualificationText -Content $content -Fragment $entry.Key -Description "the evidence file $($entry.Key)"
        Assert-QualificationText -Content $content -Fragment $entry.Value.Sha256 -Description "the $($entry.Key) evidence SHA-256"
    }
}

function Assert-QualificationReportSet
{
    param([Parameter(Mandatory = $true)][string] $ReportDirectory)

    $paths = @{
        Jit = Join-Path $ReportDirectory 'jit-paired.json'
        Aot = Join-Path $ReportDirectory 'aot-paired.json'
        RealJit = Join-Path $ReportDirectory 'real-yolov8n-jit-paired.json'
        RealAotTimeout = Join-Path $ReportDirectory 'real-yolov8n-aot-timeout.json'
        RealAotFirstFrame = Join-Path $ReportDirectory 'real-yolov8n-aot-first-frame.json'
        RealAot = Join-Path $ReportDirectory 'real-yolov8n-aot-paired.json'
        Contention = Join-Path $ReportDirectory 'jit-contention.json'
        Soak = Join-Path $ReportDirectory 'soak-10m.json'
    }
    $reportNames = @{
        Jit = 'jit-paired.json'
        Aot = 'aot-paired.json'
        RealJit = 'real-yolov8n-jit-paired.json'
        RealAotTimeout = 'real-yolov8n-aot-timeout.json'
        RealAotFirstFrame = 'real-yolov8n-aot-first-frame.json'
        RealAot = 'real-yolov8n-aot-paired.json'
        Contention = 'jit-contention.json'
        Soak = 'soak-10m.json'
    }
    foreach ($entry in $paths.GetEnumerator())
    {
        Assert-Qualification (Test-Path -LiteralPath $entry.Value -PathType Leaf) "Frozen qualification report is missing: $($reportNames[$entry.Key])"
    }

    $jit = Read-QualificationReport -Path $paths.Jit -ExpectedRuntimeKind 'ManagedJit'
    $aot = Read-QualificationReport -Path $paths.Aot -ExpectedRuntimeKind 'ManagedAot'
    $realJit = Read-QualificationReport -Path $paths.RealJit -ExpectedRuntimeKind 'ManagedJit'
    $realAotFirstFrame = Read-QualificationReport -Path $paths.RealAotFirstFrame -ExpectedRuntimeKind 'ManagedAot'
    $realAot = Read-QualificationReport -Path $paths.RealAot -ExpectedRuntimeKind 'ManagedAot'
    $contention = Read-QualificationReport -Path $paths.Contention -ExpectedRuntimeKind 'ManagedJit'
    $soak = Read-QualificationReport -Path $paths.Soak -ExpectedRuntimeKind 'ManagedJit'
    $realAotTimeout = ConvertFrom-QualificationJson -Json (Get-Content -Raw -LiteralPath $paths.RealAotTimeout)
    Assert-PairedReport -Report $jit -RuntimeKind 'ManagedJit'
    Assert-PairedReport -Report $aot -RuntimeKind 'ManagedAot'
    Assert-RealPairedReport -Report $realJit
    Assert-RealAotFirstFrameReport -Report $realAotFirstFrame
    Assert-RealPairedReport -Report $realAot -RuntimeKind 'ManagedAot'
    Assert-ContentionReport -Report $contention
    Assert-SoakReport -Report $soak
    Assert-RealAotTimeoutDiagnostic -Report $realAotTimeout

    $documentationRoot = Join-Path $workspace 'docs/benchmarks/yolo-video-win-x64'
    $evidenceIdentities = @{}
    foreach ($entry in $reportNames.GetEnumerator())
    {
        $generatedIdentity = Get-QualificationFileIdentity -Path $paths[$entry.Key]
        $documentPath = Join-Path $documentationRoot $entry.Value
        Assert-Qualification (Test-Path -LiteralPath $documentPath -PathType Leaf) "Committed evidence file is missing: $($entry.Value)"
        $documentIdentity = Get-QualificationFileIdentity -Path $documentPath
        Assert-Qualification ($documentIdentity.Length -eq $generatedIdentity.Length -and $documentIdentity.Sha256 -ceq $generatedIdentity.Sha256) "Committed evidence $($entry.Value) is not byte-identical to the validated report."
        $evidenceIdentities[$entry.Value] = $generatedIdentity
    }
    Assert-QualificationReadme -Path (Join-Path $documentationRoot 'README.md') -Jit $jit -Aot $aot -RealJit $realJit -RealAotFirstFrame $realAotFirstFrame -RealAot $realAot -Contention $contention -Soak $soak -RealAotTimeout $realAotTimeout -EvidenceIdentities $evidenceIdentities
}

function Test-WebHost
{
    param([Parameter(Mandatory = $true)][string] $Executable)

    $port = 5189 + (Get-Random -Minimum 0 -Maximum 1000)
    $environment = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::OrdinalIgnoreCase)
    $environment['MAOMI_ADMIN_KEY'] = 'qualification-admin-key'
    $environment['MAOMI_API_KEY'] = 'qualification-api-key'
    $process = Start-Process -FilePath $Executable -ArgumentList @('--urls', "http://127.0.0.1:$port") `
        -WorkingDirectory (Split-Path -Parent $Executable) -PassThru -NoNewWindow -Environment $environment
    try
    {
        for ($attempt = 0; $attempt -lt 60; $attempt++)
        {
            if ($process.HasExited)
            {
                throw "Web Native AOT host exited with code $($process.ExitCode)."
            }
            try
            {
                $response = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 2
                if ($response.StatusCode -eq 200 -and $response.Content -ceq 'ok')
                {
                    return
                }
            }
            catch
            {
            }
            Start-Sleep -Milliseconds 250
        }
        throw 'Web Native AOT health endpoint did not become ready.'
    }
    finally
    {
        if (-not $process.HasExited)
        {
            Stop-Process -Id $process.Id
            $process.WaitForExit(15000) | Out-Null
        }
    }
}

Assert-Under -Path $reportRoot -Root $artifactsRoot -Name 'ReportDestination'
Assert-Qualification (-not ($Preflight -and $ValidateReportsOnly)) 'Preflight and ValidateReportsOnly are mutually exclusive.'
Assert-Qualification ($PackageVersion -cmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$') 'PackageVersion is not an exact semantic version.'

$FrozenPackagePath = Resolve-QualificationInputPath -Path $FrozenPackagePath
$ModelDirectory = Resolve-QualificationInputPath -Path $ModelDirectory
$RealModelDirectory = Resolve-QualificationInputPath -Path $RealModelDirectory
$ApprovedVendorZip = Resolve-QualificationInputPath -Path $ApprovedVendorZip
Assert-Qualification (Test-Path -LiteralPath $FrozenPackagePath -PathType Leaf) 'FrozenPackagePath does not exist.'
Assert-Qualification ([IO.Path]::GetFileName($FrozenPackagePath) -ceq "Maomi.LLM.Runtime.Vision.Video.FFmpeg.$PackageVersion.nupkg") 'FrozenPackagePath has the wrong package file name.'

$expectedVersion = ([xml](Get-Content -Raw -LiteralPath (Join-Path $workspace 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText
Assert-Qualification ($PackageVersion -ceq $expectedVersion) "PackageVersion must be $expectedVersion."
$frozenPackageIdentity = Get-QualificationFileIdentity -Path $FrozenPackagePath
Assert-Qualification ($frozenPackageIdentity.Length -eq 37098482) 'FrozenPackagePath length is not the release 0.1.5 package length.'
Assert-Qualification ($frozenPackageIdentity.Sha256 -ceq '4c4cf470193b93e27601fa79c930424e4b8cd94dd85c671c3595ece6a8b2191d') 'FrozenPackagePath SHA-256 is not the release 0.1.5 package hash.'
$fixtureModelIdentity = Get-QualificationModelIdentity -Directory $ModelDirectory -Name 'ModelDirectory'
$realModelIdentity = Get-QualificationModelIdentity -Directory $RealModelDirectory -Name 'RealModelDirectory'
Assert-Qualification ($fixtureModelIdentity.Length -eq 433 -and $fixtureModelIdentity.Sha256 -ceq 'ba40b6afa29b810f6d45308bbd301e22da0528a2b4632fb7f3ffa5936d81d7bf') 'ModelDirectory is not the frozen 433-byte YOLO fixture model.'
Assert-Qualification ($realModelIdentity.Length -eq 12836451 -and $realModelIdentity.Sha256 -ceq 'a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d') 'RealModelDirectory is not the frozen YOLOv8n model.'
Assert-Qualification (Test-Path -LiteralPath $ApprovedVendorZip -PathType Leaf) 'ApprovedVendorZip does not exist.'

$requiredFiles = @(
    'tools/video/verify-ffmpeg-vendor.ps1',
    'tools/video/test-yolo-video-package.ps1',
    'tools/video/run-yolo-video-benchmark.ps1',
    'tools/video/run-yolo-video-soak.ps1',
    'tools/pack-runtime-modules.ps1',
    'tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj',
    'tests/Maomi.LLM.Web.Video.Tests/Maomi.LLM.Web.Video.Tests.csproj',
    'examples/Maomi.LLM.Yolo.Video.QuickStart/Maomi.LLM.Yolo.Video.QuickStart.csproj',
    'benchmarks/Maomi.LLM.Yolo.Video.Benchmarks/Maomi.LLM.Yolo.Video.Benchmarks.csproj'
)
foreach ($file in $requiredFiles)
{
    Assert-RequiredFile $file
}

Assert-RequiredDirectory 'tests/Maomi.LLM.Video.Tests/fixtures/video'
Assert-RequiredFile 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json'
$sourceLockIdentity = Get-QualificationFileIdentity -Path (Join-Path $workspace 'tools/video/ffmpeg-vendor.lock.json')
$vendorManifestIdentity = Get-QualificationFileIdentity -Path (Join-Path $workspace 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json')
$fixtureRoot = Join-Path $workspace 'tests/Maomi.LLM.Video.Tests/fixtures/video'
$fixtureIdentities = @{
    H264 = @{
        Media = Get-QualificationFileIdentity -Path (Join-Path $fixtureRoot 'h264-1080p.mp4')
        Manifest = Get-QualificationFileIdentity -Path (Join-Path $fixtureRoot 'h264-1080p.manifest.json')
    }
    H265 = @{
        Media = Get-QualificationFileIdentity -Path (Join-Path $fixtureRoot 'h265-1080p.mkv')
        Manifest = Get-QualificationFileIdentity -Path (Join-Path $fixtureRoot 'h265-1080p.manifest.json')
    }
}

$jitReport = Join-Path $reportRoot 'jit-paired.json'
$aotReport = Join-Path $reportRoot 'aot-paired.json'
$realJitReport = Join-Path $reportRoot 'real-yolov8n-jit-paired.json'
$realAotTimeoutReport = Join-Path $reportRoot 'real-yolov8n-aot-timeout.json'
$contentionReport = Join-Path $reportRoot 'jit-contention.json'
$soakReport = Join-Path $reportRoot 'soak-10m.json'
$previousPackagePath = $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH
try
{
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $frozenPackageIdentity.Path

    Invoke-QualificationStep 'guard inputs and source contracts' {
        Assert-NoForbiddenProductionTerms
        Assert-NoMixedConvenienceContract
    }

    . (Join-Path $workspace 'tools/video/verify-ffmpeg-vendor.ps1')
    $vendorLock = Get-FfmpegVendorLock -Path (Join-Path $workspace 'tools/video/ffmpeg-vendor.lock.json')
    $resolvedVendorZip = Assert-FfmpegArchiveIdentity -ZipPath $ApprovedVendorZip -Lock $vendorLock

    Invoke-QualificationStep 'verify approved FFmpeg archive and payload' {
        Assert-FfmpegArchiveStructure -ZipPath $resolvedVendorZip -Lock $vendorLock
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/verify-ffmpeg-vendor.ps1'))
    }

    if ($Preflight)
    {
        Assert-ExactStagedAllowlist
        Invoke-CommandChecked -File 'git' -Arguments @('diff', '--cached', '--check')
        Write-Host 'PASS YOLO video qualification preflight.'
        return
    }

    if ($ValidateReportsOnly)
    {
        Invoke-QualificationStep 'validate frozen qualification reports and repository state' {
            Assert-QualificationReportSet -ReportDirectory $reportRoot
            Assert-NoForbiddenProductionTerms
            Assert-NoMixedConvenienceContract
            Assert-ExactStagedAllowlist
            Invoke-CommandChecked -File 'git' -Arguments @('diff', '--check')
            Invoke-CommandChecked -File 'git' -Arguments @('diff', '--cached', '--check')
        }
        Write-Host 'PASS frozen YOLO video report validation; full qualification commands were intentionally not rerun.'
        return
    }

    New-Item -ItemType Directory -Path $reportRoot -Force | Out-Null

    Invoke-QualificationStep 'run retained managed video suites' {
        foreach ($mode in @('--contracts', '--ownership-geometry', '--image-view', '--managed-session', '--ffmpeg-fixtures', '--ffmpeg-abi'))
        {
            Invoke-CommandChecked -File 'dotnet' -Arguments @('run', '--project', (Join-Path $workspace 'tests/Maomi.LLM.Video.Tests'), '-c', 'Release', '--', $mode)
        }
    }

    Invoke-QualificationStep 'run FFmpeg file, RTSP, parity, and convenience suites' {
        foreach ($mode in @('--ffmpeg-file', '--ffmpeg-rtsp', '--media-convenience'))
        {
            Invoke-CommandChecked -File 'dotnet' -Arguments @('run', '--project', (Join-Path $workspace 'tests/Maomi.LLM.Video.Tests'), '-c', 'Release', '--', $mode, $ModelDirectory)
        }
    }

    Invoke-QualificationStep 'qualify isolated package and AOT consumer' {
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/pack-runtime-modules.ps1'))
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/test-yolo-video-package.ps1'), '-PackageVersion', $PackageVersion, '-ModelDirectory', $ModelDirectory)
    }

    Invoke-QualificationStep 'run complete Web video lifecycle suite' {
        foreach ($mode in @('--contracts', '--upload', '--live-coordinator', '--sse-stop', '--retention', '--shutdown'))
        {
            $arguments = @('run', '--project', (Join-Path $workspace 'tests/Maomi.LLM.Web.Video.Tests'), '-c', 'Release', '--', $mode)
            if ($mode -ne '--contracts' -and $mode -ne '--retention')
            {
                $arguments += $ModelDirectory
            }
            Invoke-CommandChecked -File 'dotnet' -Arguments $arguments
        }
    }

    $webPublish = Join-Path $reportRoot 'web-aot'
    Invoke-QualificationStep 'publish and start Web Native AOT' {
        Invoke-CommandChecked -File 'dotnet' -Arguments @('publish', (Join-Path $workspace 'src/Maomi.LLM.Web'), '-c', 'Release', '-r', 'win-x64', '-p:PublishAot=true', '-o', $webPublish)
        Test-WebHost -Executable (Join-Path $webPublish 'Maomi.LLM.Web.exe')
    }

    Invoke-QualificationStep 'run paired JIT video benchmark' {
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/run-yolo-video-benchmark.ps1'), '-Runtime', 'Jit', '-ModelDirectory', $ModelDirectory, '-ReportPath', $jitReport)
    }

    Invoke-QualificationStep 'run paired AOT video benchmark' {
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/run-yolo-video-benchmark.ps1'), '-Runtime', 'Aot', '-ModelDirectory', $ModelDirectory, '-ReportPath', $aotReport)
    }

    Invoke-QualificationStep 'run real-model JIT paired video benchmark' {
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/run-yolo-video-benchmark.ps1'), '-Runtime', 'Jit', '-Mode', 'RealModelDiagnostic', '-ModelDirectory', $RealModelDirectory, '-ReportPath', $realJitReport)
    }

    Invoke-QualificationStep 'run JIT contention benchmark' {
        Invoke-CommandChecked -File 'dotnet' -Arguments @('run', '--project', (Join-Path $workspace 'benchmarks/Maomi.LLM.Yolo.Video.Benchmarks'), '-c', 'Release', '--', '--contention', '--model', $ModelDirectory, '--report', $contentionReport)
    }

    Invoke-QualificationStep 'run required ten-minute ownership soak' {
        Invoke-CommandChecked -File 'pwsh' -Arguments @('-NoProfile', '-File', (Join-Path $workspace 'tools/video/run-yolo-video-soak.ps1'), '-DurationSeconds', '600', '-ModelDirectory', $RealModelDirectory, '-ReportPath', $soakReport)
    }

    Invoke-QualificationStep 'validate qualification reports and repository state' {
        Assert-QualificationReportSet -ReportDirectory $reportRoot
        Assert-NoForbiddenProductionTerms
        Assert-NoMixedConvenienceContract
        Assert-ExactStagedAllowlist
        Invoke-CommandChecked -File 'git' -Arguments @('diff', '--check')
        Invoke-CommandChecked -File 'git' -Arguments @('diff', '--cached', '--check')
    }

    Write-Host 'PASS win-x64 YOLO video qualification.'
}
finally
{
    $env:MAOMI_YOLO_VIDEO_PACKAGE_PATH = $previousPackagePath
}
