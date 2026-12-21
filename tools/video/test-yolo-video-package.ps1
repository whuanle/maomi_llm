param(
    [string]$OutputRoot = ('artifacts/yolo-video-package/' + [guid]::NewGuid().ToString('N')),
    [string]$PlatformSource = 'https://api.nuget.org/v3/index.json',
    [string]$PackageVersion,
    [Parameter(Mandatory = $true)][string]$ModelDirectory,
    [string]$FixtureRoot = 'tests/Maomi.LLM.Video.Tests/fixtures/video',
    [ValidateSet('win-x64', 'linux-x64')]
    [string]$RuntimeIdentifier = $(if ($IsWindows) { 'win-x64' } elseif ($IsLinux) {
        'linux-x64'
    } else { throw 'Unsupported host; select win-x64 or linux-x64 on a supported host.' })
)

$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if (!$PackageVersion) {
    $buildProps = Join-Path $workspace 'Directory.Build.props'
    $PackageVersion = ([xml](Get-Content -Raw -LiteralPath $buildProps)).Project.PropertyGroup.MaomiPackageVersion.InnerText
    if (!$PackageVersion) { throw 'MaomiPackageVersion is missing.' }
}

$allowed = [IO.Path]::GetFullPath((Join-Path $workspace 'artifacts')) +
    [IO.Path]::DirectorySeparatorChar
$root = [IO.Path]::GetFullPath((Join-Path $workspace $OutputRoot))
if (-not $root.StartsWith($allowed, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Consumer output must remain under workspace artifacts.'
}
if (Test-Path -LiteralPath $root) { throw 'Choose a fresh consumer output root.' }
$fixture = [IO.Path]::GetFullPath((Join-Path $workspace $FixtureRoot))
$model = [IO.Path]::GetFullPath($ModelDirectory)
if (-not (Test-Path -LiteralPath $model -PathType Container)) {
    throw "Model directory is missing: $model"
}
if (-not (Test-Path -LiteralPath $fixture -PathType Container)) {
    throw "Fixture root is missing: $fixture"
}

$packageReference = 'Maomi.LLM.Runtime.Vision.Yolo.Media'
$packageIds = @(
    'Maomi.LLM.Image',
    'Maomi.LLM.Image.SkiaSharp',
    'Maomi.LLM.Runtime',
    'Maomi.LLM.Runtime.Onnx',
    'Maomi.LLM.Runtime.Vision.StbImageSharp',
    'Maomi.LLM.Runtime.Vision.Video',
    'Maomi.LLM.Runtime.Vision.Video.FFmpeg',
    'Maomi.LLM.Runtime.Vision.Yolo',
    'Maomi.LLM.Runtime.Vision.Yolo.Media'
)
$ffmpegFilesByRid = [ordered]@{
    'win-x64' = @(
        'avformat-61.dll',
        'avcodec-61.dll',
        'avutil-59.dll',
        'swscale-8.dll',
        'swresample-5.dll'
    )
    'linux-x64' = @(
        'libavformat.so.61',
        'libavcodec.so.61',
        'libavutil.so.59',
        'libswscale.so.8',
        'libswresample.so.5'
    )
}
$ridEntriesByRid = [ordered]@{}
foreach ($rid in $ffmpegFilesByRid.Keys) {
    $ridEntriesByRid[$rid] = @($ffmpegFilesByRid[$rid] | ForEach-Object {
        "runtimes/$rid/native/$_"
    }) + "runtimes/$rid/native/FFMPEG-VENDOR-MANIFEST.json"
}
$ridEntries = @($ridEntriesByRid.Keys | ForEach-Object {
    $ridEntriesByRid[$_]
})
$hostRid = if ($IsWindows) { 'win-x64' } elseif ($IsLinux) { 'linux-x64' }
if ($RuntimeIdentifier -ne $hostRid) {
    throw "Selected RID '$RuntimeIdentifier' cannot run the consumer on host RID '$hostRid'. The publication graph is intentionally validated only on its host RID."
}
$noticeEntries = @(
    'notices/FFMPEG-COPYRIGHT.txt',
    'notices/FFMPEG-SOURCE-OFFER.md',
    'notices/FFMPEG-LINUX-SOURCE-OFFER.md',
    'notices/LGPL-3.0-or-later.txt',
    'notices/GPL-3.0-or-later.txt'
)
$feed = Join-Path $root 'feed'
$evidencePath = Join-Path $root 'evidence.json'
New-Item -ItemType Directory -Path $root | Out-Null
Copy-Item -LiteralPath (Join-Path $workspace 'global.json') -Destination (Join-Path $root 'global.json')

function Invoke-Checked([scriptblock]$Action, [string]$Description) {
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "$Description failed: $LASTEXITCODE" }
}

function Assert-ExactSet(
    [string[]]$Expected,
    [string[]]$Actual,
    [string]$Description
) {
    $expectedSorted = @($Expected | Sort-Object)
    $actualSorted = @($Actual | Sort-Object)
    if ($expectedSorted.Count -ne $actualSorted.Count -or
        (Compare-Object $expectedSorted $actualSorted)) {
        throw "$Description changed. Expected [$($expectedSorted -join ', ')]; actual [$($actualSorted -join ', ')]."
    }
}

function Assert-PackagePayloadBoundary(
    [IO.Compression.ZipArchive]$Archive,
    [string]$PackageId,
    [string[]]$Frameworks
) {
    $managed = @($Archive.Entries | Where-Object FullName -like 'lib/*/*.dll' |
        ForEach-Object FullName)
    $expectedManaged = @($Frameworks | ForEach-Object {
        "lib/$_/$PackageId.dll"
    })
    Assert-ExactSet $expectedManaged $managed "Managed dependency assemblies for $PackageId"

    $expectedRuntime = if ($PackageId -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
        @($ridEntries)
    }
    else {
        @()
    }
    Assert-ExactSet $expectedRuntime @($Archive.Entries |
        Where-Object FullName -like 'runtimes/*' | ForEach-Object FullName) `
        "Runtime payload for $PackageId"

    $expectedLegal = if ($PackageId -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
        @($noticeEntries)
    }
    else {
        @()
    }
    $legal = @($Archive.Entries | Where-Object {
        $_.FullName -like 'notices/*' -or
            [IO.Path]::GetFileName($_.FullName) -match
                '^(?i:LICENSE|LICENCE|COPYING|COPYRIGHT|NOTICE|THIRD-PARTY-NOTICES)(?:[.-].*)?$'
    } | ForEach-Object FullName)
    Assert-ExactSet $expectedLegal $legal "Legal payload for $PackageId"

    $expectedBuild = if ($PackageId -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
        @('buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets')
    }
    else {
        @()
    }
    $build = @($Archive.Entries | Where-Object {
        $_.FullName -match '^(build|buildTransitive|buildMultiTargeting)/'
    } | ForEach-Object FullName)
    Assert-ExactSet $expectedBuild $build "Build payload for $PackageId"

    $expectedNative = if ($PackageId -eq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') {
        @($ridEntries | Where-Object { $_ -notlike '*/FFMPEG-VENDOR-MANIFEST.json' })
    }
    else {
        @()
    }
    $nativeExtensions = @('.dll', '.so', '.dylib', '.a', '.lib', '.node', '.exe')
    $native = @($Archive.Entries | Where-Object {
        $_.FullName -notlike 'lib/*' -and (
            [IO.Path]::GetExtension($_.FullName).ToLowerInvariant() -in $nativeExtensions -or
            $_.FullName -match '^runtimes/.+/native/.+\.so\.\d+$'
        )
    } | ForEach-Object FullName)
    Assert-ExactSet $expectedNative $native "Native dependency binaries for $PackageId"
}

function Get-ZipEntryHash(
    [IO.Compression.ZipArchive]$Archive,
    [string]$EntryName
) {
    $entry = $Archive.GetEntry($EntryName)
    if (!$entry) { throw "Package entry is missing: $EntryName" }
    $stream = $entry.Open()
    try {
        $hash = [Security.Cryptography.SHA256]::Create()
        try { return [Convert]::ToHexString($hash.ComputeHash($stream)) }
        finally { $hash.Dispose() }
    }
    finally { $stream.Dispose() }
}

function Get-ZipEntryText(
    [IO.Compression.ZipArchive]$Archive,
    [string]$EntryName
) {
    $entry = $Archive.GetEntry($EntryName)
    if (!$entry) { throw "Package entry is missing: $EntryName" }
    $reader = [IO.StreamReader]::new($entry.Open())
    try { return $reader.ReadToEnd() }
    finally { $reader.Dispose() }
}

function Assert-ExpectedFailure(
    [scriptblock]$Action,
    [string]$ExpectedMessage,
    [string]$Description
) {
    $failure = $null
    try {
        & $Action | Out-Null
    }
    catch {
        $failure = $_
    }
    if (!$failure) {
        throw "$Description was unexpectedly accepted."
    }
    if ($failure.Exception.Message -notlike "*$ExpectedMessage*") {
        throw "$Description failed for the wrong reason: $($failure.Exception.Message)"
    }
}

function Add-ZipMutation([string]$Path, [string]$EntryName) {
    $archive = [IO.Compression.ZipFile]::Open($Path, [IO.Compression.ZipArchiveMode]::Update)
    try {
        $entry = $archive.CreateEntry($EntryName)
        $stream = $entry.Open()
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes('payload-boundary-negative-test')
            $stream.Write($bytes, 0, $bytes.Length)
        }
        finally {
            $stream.Dispose()
        }
    }
    finally {
        $archive.Dispose()
    }
}

function Assert-PackagePayloadMutationRejected(
    [string]$SourcePackage,
    [string]$PackageId,
    [string]$EntryName,
    [string]$ExpectedMessage,
    [string]$MutationRoot,
    [string[]]$Frameworks
) {
    $mutation = Join-Path $MutationRoot `
        ($PackageId + '-' + [guid]::NewGuid().ToString('N') + '.nupkg')
    Copy-Item -LiteralPath $SourcePackage -Destination $mutation
    Add-ZipMutation -Path $mutation -EntryName $EntryName
    $archive = [IO.Compression.ZipFile]::OpenRead($mutation)
    try {
        Assert-ExpectedFailure -Description "Package mutation $EntryName" `
            -ExpectedMessage $ExpectedMessage -Action {
                Assert-PackagePayloadBoundary -Archive $archive `
                    -PackageId $PackageId -Frameworks $Frameworks
            }
    }
    finally {
        $archive.Dispose()
    }
}

function Assert-EntryMatchesFile(
    [IO.Compression.ZipArchive]$Archive,
    [string]$EntryName,
    [string]$SourcePath
) {
    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
        throw "Package source file is missing: $SourcePath"
    }
    $entry = $Archive.GetEntry($EntryName)
    if (!$entry) { throw "Package entry is missing: $EntryName" }
    $file = Get-Item -LiteralPath $SourcePath
    if ($entry.Length -ne $file.Length) {
        throw "Package entry length changed: $EntryName"
    }
    $entryHash = Get-ZipEntryHash $Archive $EntryName
    $fileHash = (Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256).Hash
    if ($entryHash -ne $fileHash) {
        throw "Package entry bytes changed from source: $EntryName"
    }
    return [ordered]@{
        entry = $EntryName
        bytes = $entry.Length
        sha256 = $entryHash.ToLowerInvariant()
    }
}

function Read-ConsumerProject([string]$Directory) {
    $project = @(Get-ChildItem -LiteralPath $Directory -File -Filter '*.csproj')
    if ($project.Count -ne 1) { throw 'Each staged consumer must have exactly one project.' }
    [xml]$xml = Get-Content -Raw -LiteralPath $project[0].FullName
    $packages = @($xml.Project.ItemGroup.PackageReference)
    if ($packages.Count -ne 1 -or $packages[0].Include -ne $packageReference -or
        $packages[0].Version -ne '$(MaomiPackageVersion)') {
        throw 'Consumer must contain exactly one versioned Yolo.Media PackageReference.'
    }
    if (@($xml.SelectNodes('//*[local-name()="ProjectReference"]')).Count -ne 0 -or
        @($xml.SelectNodes('//*[local-name()="Reference"]')).Count -ne 0) {
        throw 'Consumer must not leak a project or direct assembly reference.'
    }
    $authored = Get-ChildItem -LiteralPath $Directory -Recurse -File |
        Where-Object Extension -in '.cs', '.csproj', '.config', '.props', '.targets'
    foreach ($file in $authored) {
        if ((Get-Content -Raw -LiteralPath $file.FullName) -match 'F:\\workspace|ProjectReference|HintPath') {
            throw "Consumer has a workspace reference leak: $($file.FullName)"
        }
    }
    return $project[0].FullName
}

function Assert-PublishGraph(
    [string]$Publish,
    [string]$RuntimeIdentifier,
    [hashtable]$NativeHashes,
    [hashtable]$NativeLengths,
    [hashtable]$ManifestHashes
) {
    $selectedFfmpegFiles = @($ffmpegFilesByRid[$RuntimeIdentifier])
    $selectedRidEntries = @($ridEntriesByRid[$RuntimeIdentifier])
    $ridRoot = Join-Path $Publish `
        ("runtimes/$RuntimeIdentifier/native").Replace('/', [IO.Path]::DirectorySeparatorChar)
    $runtimeRoot = Join-Path $Publish 'runtimes'
    $rids = @(Get-ChildItem -LiteralPath $runtimeRoot -Directory |
        Where-Object Name -ne $RuntimeIdentifier)
    if ($rids.Count -ne 0) {
        throw "Publish leaked another RID while publishing ${RuntimeIdentifier}: $($rids.Name -join ', ')."
    }
    $ridDirectories = @(Get-ChildItem -LiteralPath $ridRoot -Recurse -Directory)
    if ($ridDirectories.Count -ne 0) {
        throw "Publish RID root leaked a native subdirectory: $($ridDirectories.Name -join ', ')"
    }
    $expectedRidFiles = @($selectedRidEntries | ForEach-Object {
        Join-Path $Publish $_.Replace('/', [IO.Path]::DirectorySeparatorChar)
    })
    Assert-ExactSet $expectedRidFiles @(Get-ChildItem -LiteralPath $ridRoot -File |
        Select-Object -ExpandProperty FullName) 'Published FFmpeg RID contents'
    $ffmpegFilesAtOutput = @(Get-ChildItem -LiteralPath $Publish -Recurse -File |
        Where-Object Name -in $selectedFfmpegFiles)
    Assert-ExactSet @($selectedFfmpegFiles | ForEach-Object { "$(Join-Path $ridRoot $_)" }) `
        @($ffmpegFilesAtOutput.FullName) 'Published FFmpeg module locations'
    foreach ($fileName in $selectedFfmpegFiles) {
        $path = Join-Path $ridRoot $fileName
        $actual = Get-Item -LiteralPath $path
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
        $moduleKey = "$RuntimeIdentifier/$fileName"
        if ($actual.Length -ne $NativeLengths[$moduleKey] -or
            $hash -ne $NativeHashes[$moduleKey]) {
            throw "Published FFmpeg module changed for ${RuntimeIdentifier}: $fileName"
        }
    }
    $publishedManifest = Join-Path $ridRoot 'FFMPEG-VENDOR-MANIFEST.json'
    if ((Get-FileHash -LiteralPath $publishedManifest -Algorithm SHA256).Hash -ne
        $ManifestHashes[$RuntimeIdentifier]) {
        throw "Published FFmpeg manifest hash changed for $RuntimeIdentifier."
    }
    $notices = Join-Path $Publish 'THIRD-PARTY-NOTICES'
    Assert-ExactSet @($noticeEntries | ForEach-Object { Split-Path $_ -Leaf }) `
        @(Get-ChildItem -LiteralPath $notices -File | Select-Object -ExpandProperty Name) `
        'Published FFmpeg notices'
}

function Assert-PublishPayloadMutationRejected(
    [string]$Publish,
    [string]$RuntimeIdentifier,
    [hashtable]$NativeHashes,
    [hashtable]$NativeLengths,
    [hashtable]$ManifestHashes
) {
    $unexpectedName = if ($RuntimeIdentifier -eq 'win-x64') {
        'unexpected-native.dll'
    } else {
        'unexpected-native.so.999'
    }
    $unexpected = Join-Path $Publish `
        ("runtimes/$RuntimeIdentifier/native/$unexpectedName").Replace(
            '/', [IO.Path]::DirectorySeparatorChar)
    [IO.File]::WriteAllBytes($unexpected, [byte[]](1, 2, 3, 4))
    try {
        Assert-ExpectedFailure -Description 'Published unexpected native module' `
            -ExpectedMessage 'Published FFmpeg RID contents changed' -Action {
                Assert-PublishGraph -Publish $Publish `
                    -RuntimeIdentifier $RuntimeIdentifier -NativeHashes $NativeHashes `
                    -NativeLengths $NativeLengths -ManifestHashes $ManifestHashes
            }
    }
    finally {
        Remove-Item -LiteralPath $unexpected -Force -ErrorAction SilentlyContinue
    }
}

Invoke-Checked {
    & (Join-Path $workspace 'tools/pack-runtime-modules.ps1') `
        -OutputPath $feed -Version $PackageVersion -ModuleIds $packageReference
} 'Package graph packing'

Add-Type -AssemblyName System.IO.Compression.FileSystem
$packages = @(Get-ChildItem -LiteralPath $feed -File -Filter '*.nupkg')
$expectedPackages = @($packageIds | ForEach-Object { "$_.$PackageVersion.nupkg" })
Assert-ExactSet $expectedPackages @($packages.Name) 'Internal package set'
$payloadEvidence = [Collections.Generic.List[object]]::new()
$nativeHashes = @{}
$nativeLengths = @{}
$manifestHashes = @{}
$ffmpegProject = Join-Path $workspace 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
$buildProps = Join-Path $workspace 'Directory.Build.props'
$frameworks = ([xml](Get-Content -Raw -LiteralPath $buildProps)).Project.PropertyGroup.MaomiTargetFrameworks.Split(';')
foreach ($package in $packages) {
    $zip = [IO.Compression.ZipFile]::OpenRead($package.FullName)
    try {
        $nuspecEntry = @($zip.Entries | Where-Object FullName -like '*.nuspec')
        if ($nuspecEntry.Count -ne 1) { throw "Invalid nuspec count in $($package.Name)." }
        [xml]$nuspec = Get-ZipEntryText $zip $nuspecEntry[0].FullName
        $id = [string]$nuspec.package.metadata.id
        Assert-PackagePayloadBoundary -Archive $zip -PackageId $id -Frameworks $frameworks
        if ($id -ne 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') { continue }

        Assert-ExactSet $ridEntries @($zip.Entries | Where-Object FullName -like 'runtimes/*' |
            ForEach-Object FullName) 'FFmpeg RID payload'
        Assert-ExactSet $noticeEntries @($zip.Entries | Where-Object FullName -like 'notices/*' |
            ForEach-Object FullName) 'FFmpeg legal payload'
        Assert-ExactSet @('buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets') `
            @($zip.Entries | Where-Object FullName -like 'buildTransitive/*' |
                ForEach-Object FullName) 'FFmpeg transitive targets'

        foreach ($rid in $ffmpegFilesByRid.Keys) {
            $manifestEntry = "runtimes/$rid/native/FFMPEG-VENDOR-MANIFEST.json"
            $manifestSource = Join-Path $ffmpegProject `
                $manifestEntry.Replace('/', [IO.Path]::DirectorySeparatorChar)
            $manifestEvidence = Assert-EntryMatchesFile $zip $manifestEntry $manifestSource
            $payloadEvidence.Add($manifestEvidence)
            $manifestHashes[$rid] = $manifestEvidence.sha256.ToUpperInvariant()

            $manifest = (Get-ZipEntryText $zip $manifestEntry) | ConvertFrom-Json
            if ($manifest.architecture -ne $rid) {
                throw "FFmpeg manifest architecture mismatch for ${rid}: $($manifest.architecture)."
            }
            $manifestFiles = if ($rid -eq 'win-x64') {
                @($manifest.files | ForEach-Object {
                    [pscustomobject]@{
                        Path = [string]$_.path
                        Length = [long]$_.length
                        Sha256 = [string]$_.sha256
                    }
                })
            }
            else {
                @($manifest.libraries | ForEach-Object {
                    [pscustomobject]@{
                        Path = [string]$_.fileName
                        Length = [long]$_.length
                        Sha256 = [string]$_.sha256
                    }
                })
            }
            Assert-ExactSet $ffmpegFilesByRid[$rid] @($manifestFiles.Path) `
                "FFmpeg admitted module graph for $rid"
            foreach ($file in $manifestFiles) {
                $entryName = "runtimes/$rid/native/$($file.Path)"
                $sourcePath = Join-Path $ffmpegProject `
                    $entryName.Replace('/', [IO.Path]::DirectorySeparatorChar)
                $evidence = Assert-EntryMatchesFile $zip $entryName $sourcePath
                $payloadEvidence.Add($evidence)
                if ($evidence.sha256 -ne $file.Sha256.ToLowerInvariant()) {
                    throw "FFmpeg package module does not match its $rid manifest: $($file.Path)"
                }
                $moduleKey = "$rid/$($file.Path)"
                $nativeHashes[$moduleKey] = $file.Sha256.ToUpperInvariant()
                $nativeLengths[$moduleKey] = $file.Length
            }
        }
        foreach ($noticeEntry in $noticeEntries) {
            $noticeSource = Join-Path $ffmpegProject `
                $noticeEntry.Replace('/', [IO.Path]::DirectorySeparatorChar)
            $payloadEvidence.Add((Assert-EntryMatchesFile $zip $noticeEntry $noticeSource))
        }
        $targetEntry = 'buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets'
        $targetSource = Join-Path $ffmpegProject `
            $targetEntry.Replace('/', [IO.Path]::DirectorySeparatorChar)
        $payloadEvidence.Add((Assert-EntryMatchesFile $zip $targetEntry $targetSource))
        $targetText = Get-ZipEntryText $zip $targetEntry
        if ($targetText -match '(?i)<None\s+Include="[^"]*\*') {
            throw 'FFmpeg transitive target contains a wildcard Include.'
        }
        [xml]$target = $targetText
        Assert-ExactSet ($ridEntries + @($noticeEntries | ForEach-Object {
                if ($_ -match '^notices/(.+)$') { "notices/$($Matches[1])" }
            })) @($target.Project.ItemGroup.None.Include | ForEach-Object {
                ($_ -replace '^\$\(MSBuildThisFileDirectory\)\.\.[/\\]', '') -replace '\\', '/'
            }) 'FFmpeg transitive target includes'
    }
    finally { $zip.Dispose() }
}
if ($nativeHashes.Count -ne 10 -or $nativeLengths.Count -ne 10 -or
    $manifestHashes.Count -ne 2) {
    throw 'FFmpeg package graph did not yield exactly two RID manifests and ten hashed modules.'
}

$mutationRoot = Join-Path $root 'payload-guard-negative'
New-Item -ItemType Directory -Path $mutationRoot | Out-Null
$imagePackage = Join-Path $feed "Maomi.LLM.Image.$PackageVersion.nupkg"
$ffmpegPackage = Join-Path $feed `
    "Maomi.LLM.Runtime.Vision.Video.FFmpeg.$PackageVersion.nupkg"
Assert-PackagePayloadMutationRejected -SourcePackage $imagePackage `
    -PackageId 'Maomi.LLM.Image' `
    -EntryName 'runtimes/win-x64/native/unexpected-native.dll' `
    -ExpectedMessage 'Runtime payload for Maomi.LLM.Image changed' `
    -MutationRoot $mutationRoot -Frameworks $frameworks
Assert-PackagePayloadMutationRejected -SourcePackage $imagePackage `
    -PackageId 'Maomi.LLM.Image' `
    -EntryName 'notices/UNAPPROVED-LEGAL.txt' `
    -ExpectedMessage 'Legal payload for Maomi.LLM.Image changed' `
    -MutationRoot $mutationRoot -Frameworks $frameworks
Assert-PackagePayloadMutationRejected -SourcePackage $ffmpegPackage `
    -PackageId 'Maomi.LLM.Runtime.Vision.Video.FFmpeg' `
    -EntryName 'runtimes/win-x64/native/msvcp140.dll' `
    -ExpectedMessage 'Runtime payload for Maomi.LLM.Runtime.Vision.Video.FFmpeg changed' `
    -MutationRoot $mutationRoot -Frameworks $frameworks
Assert-PackagePayloadMutationRejected -SourcePackage $ffmpegPackage `
    -PackageId 'Maomi.LLM.Runtime.Vision.Video.FFmpeg' `
    -EntryName 'runtimes/linux-x64/native/unexpected-native.so.999' `
    -ExpectedMessage 'Runtime payload for Maomi.LLM.Runtime.Vision.Video.FFmpeg changed' `
    -MutationRoot $mutationRoot -Frameworks $frameworks

$consumerTemplates = @(
    [pscustomobject]@{
        Name = 'jit'
        Template = 'tests/Maomi.LLM.Yolo.Video.PackageConsumer'
        Aot = $false
    },
    [pscustomobject]@{
        Name = 'aot'
        Template = 'tests/Maomi.LLM.Yolo.Video.AotConsumer'
        Aot = $true
    }
)
$oldHttpCache = $env:NUGET_HTTP_CACHE_PATH
try {
    $runs = foreach ($template in $consumerTemplates) {
        $stage = Join-Path $root "staged/$($template.Name)"
        $cache = Join-Path $root "fresh-nuget/$($template.Name)"
        $httpCache = Join-Path $root "fresh-http-cache/$($template.Name)"
        $build = Join-Path $root "build/$($template.Name)"
        $publish = Join-Path $root "publish/$($template.Name)"
        $source = Join-Path $workspace $template.Template
        New-Item -ItemType Directory -Path $stage | Out-Null
        Copy-Item -Path (Join-Path $source '*.cs') -Destination $stage
        Copy-Item -Path (Join-Path $source '*.csproj') -Destination $stage
        Copy-Item -LiteralPath (Join-Path $source 'NuGet.Config') -Destination $stage
        '<Project />' | Set-Content -LiteralPath (Join-Path $stage 'Directory.Build.props') -Encoding utf8
        '<Project />' | Set-Content -LiteralPath (Join-Path $stage 'Directory.Build.targets') -Encoding utf8
        $project = Read-ConsumerProject $stage
        $config = Join-Path $stage 'NuGet.Config'
        $escapedFeed = [Security.SecurityElement]::Escape($feed)
        $escapedPlatformSource = [Security.SecurityElement]::Escape($PlatformSource)
        @"
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="local-closure" value="$escapedFeed" />
    <add key="platform" value="$escapedPlatformSource" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="local-closure">
      <package pattern="Maomi.LLM.*" />
    </packageSource>
    <packageSource key="platform">
      <package pattern="Microsoft.*" />
      <package pattern="System.*" />
      <package pattern="runtime.*" />
      <package pattern="SkiaSharp*" />
      <package pattern="StbImageSharp" />
      <package pattern="NETStandard.Library" />
    </packageSource>
  </packageSourceMapping>
</configuration>
"@ | Set-Content -LiteralPath $config -Encoding utf8
        [xml]$nuget = Get-Content -Raw -LiteralPath $config
        $sources = @($nuget.configuration.packageSources.add)
        if ($sources.Count -ne 2 -or
            @($sources | Where-Object value -eq $feed).Count -ne 1 -or
            @($sources | Where-Object value -eq $PlatformSource).Count -ne 1) {
            throw 'Consumer NuGet.Config must contain one isolated local closure source.'
        }

        $env:NUGET_HTTP_CACHE_PATH = $httpCache
        $aotValue = $template.Aot.ToString().ToLowerInvariant()
        Invoke-Checked {
            dotnet restore $project --configfile $config --packages $cache `
                --artifacts-path $build --force-evaluate -p:NuGetAudit=false `
                "-p:MaomiPackageVersion=$PackageVersion" `
                "-p:RuntimeIdentifiers=$RuntimeIdentifier" `
                -p:SelfContained=$aotValue -p:PublishAot=$aotValue
        } "$($template.Name) consumer restore"
        $assets = @(Get-ChildItem -LiteralPath $build -Recurse -File -Filter 'project.assets.json')
        if ($assets.Count -ne 1) { throw "$($template.Name) restore did not produce one assets file." }
        if ((Get-Content -Raw -LiteralPath $assets[0].FullName) -match [regex]::Escape($workspace)) {
            throw "$($template.Name) assets leaked the workspace through a project reference."
        }
        foreach ($id in $packageIds) {
            $lower = $id.ToLowerInvariant()
            $published = Join-Path $feed "$id.$PackageVersion.nupkg"
            $restored = Join-Path $cache "$lower/$PackageVersion/$lower.$PackageVersion.nupkg"
            if ((Get-FileHash -LiteralPath $published -Algorithm SHA256).Hash -ne
                (Get-FileHash -LiteralPath $restored -Algorithm SHA256).Hash) {
                throw "Stale internal package restored for $id."
            }
        }
        $publishArguments = @(
            'publish', $project, '-c', 'Release', '-r', $RuntimeIdentifier,
            '--no-restore', '--self-contained', $aotValue, '-o', $publish,
            '--artifacts-path', $build, '-p:NuGetAudit=false',
            "-p:MaomiPackageVersion=$PackageVersion", "-p:PublishAot=$aotValue"
        )
        if ($IsWindows) {
            $publishArguments += '-p:OS=Windows_NT'
        }
        Invoke-Checked { dotnet @publishArguments } "$($template.Name) consumer publish"
        Assert-PublishGraph -Publish $publish -RuntimeIdentifier $RuntimeIdentifier `
            -NativeHashes $nativeHashes -NativeLengths $nativeLengths `
            -ManifestHashes $manifestHashes
        Assert-PublishPayloadMutationRejected -Publish $publish `
            -RuntimeIdentifier $RuntimeIdentifier `
            -NativeHashes $nativeHashes -NativeLengths $nativeLengths `
            -ManifestHashes $manifestHashes

        if ($template.Aot) {
            $executableName = if ($RuntimeIdentifier -eq 'win-x64') {
                'Maomi.LLM.Yolo.Video.AotConsumer.exe'
            } else {
                'Maomi.LLM.Yolo.Video.AotConsumer'
            }
            $executable = Join-Path $publish $executableName
            if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
                throw 'Native AOT executable is missing.'
            }
            Invoke-Checked {
                & $executable --model $model --fixture-root $fixture
            } 'Native AOT consumer execution'
        }
        else {
            $assembly = Join-Path $publish 'Maomi.LLM.Yolo.Video.PackageConsumer.dll'
            if (-not (Test-Path -LiteralPath $assembly -PathType Leaf)) {
                throw 'JIT consumer assembly is missing.'
            }
            Invoke-Checked {
                dotnet $assembly --model $model --fixture-root $fixture
            } 'JIT consumer execution'
        }

        [ordered]@{
            kind = $template.Name
            directPackageReference = $packageReference
            packageVersion = $PackageVersion
            runtimeIdentifier = $RuntimeIdentifier
            cache = $cache
            publish = $publish
        }
    }
}
finally {
    $env:NUGET_HTTP_CACHE_PATH = $oldHttpCache
}

[ordered]@{
    packageReference = $packageReference
    packageVersion = $PackageVersion
    packageRuntimes = @($ffmpegFilesByRid.Keys)
    consumerRuntime = $RuntimeIdentifier
    packages = @($packageIds)
    payload = @($payloadEvidence)
    consumers = @($runs)
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $evidencePath -Encoding utf8
Write-Output "PASS exact Yolo.Media package graph: $root"
