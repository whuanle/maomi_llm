[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)]
    [string] $ZipPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$projectRoot = Join-Path $repositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
$lockPath = Join-Path $PSScriptRoot 'ffmpeg-vendor.lock.json'
$verifierPath = Join-Path $PSScriptRoot 'verify-ffmpeg-vendor.ps1'

. $verifierPath

$lock = Get-FfmpegVendorLock -Path $lockPath
Assert-FfmpegLock -Lock $lock
$resolvedZip = Resolve-FfmpegLocalZipPath -ZipPath $ZipPath
$resolvedZip = Assert-FfmpegArchiveIdentity -ZipPath $resolvedZip -Lock $lock
Assert-FfmpegArchiveStructure -ZipPath $resolvedZip -Lock $lock

$payloadRoot = Join-Path $projectRoot 'runtimes/win-x64/native'
$noticesRoot = Join-Path $projectRoot 'notices'
[string[]] $payloadNames = @($lock.libraries | ForEach-Object fileName) + 'FFMPEG-VENDOR-MANIFEST.json'
[string[]] $legalNames = @($lock.legal.paths | ForEach-Object { [IO.Path]::GetFileName($_) })

if ([IO.Directory]::Exists($payloadRoot))
{
    [IO.FileSystemInfo[]] $entries = @(Get-ChildItem -LiteralPath $payloadRoot -Force)
    foreach ($entry in $entries)
    {
        Assert-FfmpegVendorCondition (-not $entry.PSIsContainer) "Native payload contains unexpected directory '$($entry.FullName)'."
        Assert-FfmpegVendorCondition ($payloadNames -ccontains $entry.Name) "Native payload contains unlisted file '$($entry.FullName)'."
        Assert-FfmpegVendorNoReparsePath -Path $entry.FullName
    }
}

if ([IO.Directory]::Exists($noticesRoot))
{
    [IO.FileSystemInfo[]] $entries = @(Get-ChildItem -LiteralPath $noticesRoot -Force)
    foreach ($entry in $entries)
    {
        Assert-FfmpegVendorCondition (-not $entry.PSIsContainer) "Legal notice payload contains unexpected directory '$($entry.FullName)'."
        Assert-FfmpegVendorCondition ($legalNames -ccontains $entry.Name) "Legal notice payload contains unlisted file '$($entry.FullName)'."
        Assert-FfmpegVendorNoReparsePath -Path $entry.FullName
    }
}

$stagedBytes = @{}
foreach ($admitted in $lock.archive.admittedFiles)
{
    Assert-FfmpegVendorAdmittedFilePolicy -AdmittedFile $admitted
    [byte[]] $bytes = Copy-FfmpegVendorAdmittedArchiveBytes -ZipPath $resolvedZip -AdmittedFile $admitted
    Assert-FfmpegVendorCondition ($bytes.LongLength -eq $admitted.length) "Staged member '$($admitted.archivePath)' has the wrong length."
    Assert-FfmpegVendorCondition ((Get-FfmpegVendorSha256 -Bytes $bytes) -ceq $admitted.sha256) "Staged member '$($admitted.archivePath)' has the wrong SHA-256."
    $stagedBytes[$admitted.destination] = $bytes
}

if (-not [IO.Directory]::Exists($payloadRoot))
{
    [IO.Directory]::CreateDirectory($payloadRoot) | Out-Null
}
Assert-FfmpegVendorNoReparsePath -Path $payloadRoot

foreach ($admitted in $lock.archive.admittedFiles)
{
    $destination = Join-Path $projectRoot ($admitted.destination -replace '/', [IO.Path]::DirectorySeparatorChar)
    $directory = [IO.Path]::GetDirectoryName($destination)
    if (-not [IO.Directory]::Exists($directory))
    {
        [IO.Directory]::CreateDirectory($directory) | Out-Null
    }
    Assert-FfmpegVendorNoReparsePath -Path $directory
    if ([IO.File]::Exists($destination))
    {
        Assert-FfmpegVendorNoReparsePath -Path $destination
    }
    [IO.File]::WriteAllBytes($destination, [byte[]] $stagedBytes[$admitted.destination])
}

$abiPath = Join-Path $repositoryRoot ($lock.generated.abiConstants.path -replace '/', [IO.Path]::DirectorySeparatorChar)
$abiText = New-FfmpegAbiConstantsText -Lock $lock
Write-FfmpegUtf8Lf -Path $abiPath -Text $abiText

$manifestPath = Join-Path $repositoryRoot ($lock.generated.manifest.path -replace '/', [IO.Path]::DirectorySeparatorChar)
$manifestText = New-FfmpegVendorManifestText -Lock $lock
Write-FfmpegUtf8Lf -Path $manifestPath -Text $manifestText

Assert-FfmpegVendorPayload -Lock $lock -RepositoryRoot $repositoryRoot
Write-Host 'PASS FFmpeg vendor ingest.'
