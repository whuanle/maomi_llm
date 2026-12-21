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

$payloadRoot = Join-Path $projectRoot 'runtimes/win-x64/native'
$noticesRoot = Join-Path $projectRoot 'notices'
$abiPath = Join-Path $repositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegAbiConstants.g.cs'
$transactionRoot = Join-Path $repositoryRoot ('.ffmpeg-vendor-ingest-' + [guid]::NewGuid().ToString('N'))
$stagingRepositoryRoot = Join-Path $transactionRoot 'repository'

try
{
    $lock = Get-FfmpegVendorLock -Path $lockPath
    Assert-FfmpegLock -Lock $lock
    $resolvedZip = Resolve-FfmpegLocalZipPath -ZipPath $ZipPath
    $resolvedZip = Assert-FfmpegArchiveIdentity -ZipPath $resolvedZip -Lock $lock
    Assert-FfmpegArchiveStructure -ZipPath $resolvedZip -Lock $lock

    [string[]] $payloadNames = @($lock.libraries | ForEach-Object fileName) + 'FFMPEG-VENDOR-MANIFEST.json'
    [string[]] $legalNames = @($lock.legal.paths | ForEach-Object { [IO.Path]::GetFileName($_) })
    Assert-FfmpegVendorNoReparseDestination -Path $payloadRoot
    Assert-FfmpegVendorNoReparseDestination -Path $noticesRoot
    Assert-FfmpegVendorNoReparseDestination -Path $abiPath
    if ([IO.Directory]::Exists($payloadRoot))
    {
        Assert-FfmpegVendorExactDirectoryEntries -Path $payloadRoot -ExpectedNames $payloadNames -Context 'native payload directory before ingest'
        foreach ($entry in Get-ChildItem -LiteralPath $payloadRoot -Force)
        {
            Assert-FfmpegVendorCondition (-not $entry.PSIsContainer) "Native payload contains unexpected directory '$($entry.FullName)'."
        }
    }
    Assert-FfmpegVendorCondition ([IO.Directory]::Exists($noticesRoot)) "Vendored notices directory is missing at '$noticesRoot'."
    Assert-FfmpegVendorExactDirectoryEntries -Path $noticesRoot -ExpectedNames $legalNames -Context 'legal notices directory before ingest'

    $stagedProjectBytes = @{}
    foreach ($admitted in $lock.archive.admittedFiles)
    {
        Assert-FfmpegVendorAdmittedFilePolicy -AdmittedFile $admitted
        [byte[]] $bytes = Copy-FfmpegVendorAdmittedArchiveBytes -ZipPath $resolvedZip -AdmittedFile $admitted
        Assert-FfmpegVendorCondition ($bytes.LongLength -eq $admitted.length) "Staged member '$($admitted.archivePath)' has the wrong length."
        Assert-FfmpegVendorCondition ((Get-FfmpegVendorSha256 -Bytes $bytes) -ceq $admitted.sha256) "Staged member '$($admitted.archivePath)' has the wrong SHA-256."
        $stagedProjectBytes[$admitted.destination] = $bytes
    }

    [string[]] $entryAllowlist = Read-FfmpegVendorArchiveEntryAllowlist -Lock $lock -RepositoryRoot $repositoryRoot
    Assert-FfmpegVendorCondition ($entryAllowlist.Count -eq $lock.archive.entryAllowlist.entryCount) 'Archive entry allowlist count changed before staging.'
    $allowlistPath = Get-FfmpegVendorExactCasePath -Root $repositoryRoot -RelativePath $lock.archive.entryAllowlist.path
    [byte[]] $allowlistBytes = [IO.File]::ReadAllBytes($allowlistPath)
    $allowlistBytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $allowlistBytes -Context 'Archive entry allowlist'
    Assert-FfmpegVendorIdentityText -Text ([Text.UTF8Encoding]::new($false, $true).GetString($allowlistBytes)) -Context 'Archive entry allowlist'

    foreach ($legalFile in $lock.legal.files)
    {
        if ($stagedProjectBytes.ContainsKey([string] $legalFile.path))
        {
            [byte[]] $bytes = [byte[]] $stagedProjectBytes[[string] $legalFile.path]
        }
        else
        {
            $legalPath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $legalFile.path
            [byte[]] $bytes = [IO.File]::ReadAllBytes($legalPath)
        }
        Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $legalFile -Lock $lock -Context "Legal file '$($legalFile.path)' before staging"
        $bytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bytes -Context "Legal file '$($legalFile.path)' before staging"
        $stagedProjectBytes[[string] $legalFile.path] = $bytes
    }

    $abiText = New-FfmpegAbiConstantsText -Lock $lock
    [byte[]] $abiBytes = [Text.UTF8Encoding]::new($false).GetBytes($abiText)
    Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $abiBytes -ExpectedText $abiText -ExpectedHash $lock.generated.abiConstants.sha256 -Context 'Staged FfmpegAbiConstants.g.cs'
    $manifestText = New-FfmpegVendorManifestText -Lock $lock
    [byte[]] $manifestBytes = [Text.UTF8Encoding]::new($false).GetBytes($manifestText)
    Assert-FfmpegVendorManifestBytes -ActualBytes $manifestBytes -Lock $lock

    Assert-FfmpegVendorSameVolume -FirstPath $repositoryRoot -SecondPath $transactionRoot
    Assert-FfmpegVendorNoReparseDestination -Path $transactionRoot
    [void] (New-FfmpegVendorSafeDirectory -Path $stagingRepositoryRoot -BoundaryRoot $transactionRoot)
    Assert-FfmpegVendorNoReparsePath -Path $stagingRepositoryRoot
    [byte[]] $stagedLockBytes = [IO.File]::ReadAllBytes($lockPath)
    $stagedLockBytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $stagedLockBytes -Context 'Staged vendor lock JSON'
    Assert-FfmpegVendorIdentityText -Text ([Text.UTF8Encoding]::new($false, $true).GetString($stagedLockBytes)) -Context 'Staged vendor lock JSON'

    $stagedRepositoryBytes = @{}
    $stagedRepositoryBytes[$lock.archive.entryAllowlist.path] = $allowlistBytes
    $stagedRepositoryBytes['tools/video/ffmpeg-vendor.lock.json'] = $stagedLockBytes
    foreach ($path in $stagedProjectBytes.Keys)
    {
        $stagedRepositoryBytes['src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/' + $path] = [byte[]] $stagedProjectBytes[$path]
    }
    $stagedRepositoryBytes[$lock.generated.abiConstants.path] = $abiBytes
    $stagedRepositoryBytes[$lock.generated.manifest.path] = $manifestBytes

    foreach ($relativePath in $stagedRepositoryBytes.Keys)
    {
        Assert-FfmpegVendorSafeRelativePath -Path $relativePath -Context 'Staged repository path'
        $destination = Join-Path $stagingRepositoryRoot ($relativePath -replace '/', [IO.Path]::DirectorySeparatorChar)
        Assert-FfmpegVendorNoReparseDestination -Path $destination
        Write-FfmpegVendorBytes -Path $destination -Bytes ([byte[]] $stagedRepositoryBytes[$relativePath]) -BoundaryRoot $transactionRoot
        Assert-FfmpegVendorNoReparsePath -Path $destination
    }

    Assert-FfmpegVendorPayload -Lock $lock -RepositoryRoot $stagingRepositoryRoot
    Install-FfmpegVendorStagedPayload -Lock $lock -RepositoryRoot $repositoryRoot -StagingRepositoryRoot $stagingRepositoryRoot -TransactionRoot $transactionRoot
}
catch
{
    $ingestFailure = $_
    Complete-FfmpegVendorFailedTransactionCleanup -TransactionRoot $transactionRoot -BoundaryRoot $repositoryRoot -Failure $ingestFailure
    throw
}

Complete-FfmpegVendorTransactionCleanup -TransactionRoot $transactionRoot -BoundaryRoot $repositoryRoot
Write-Host 'PASS FFmpeg vendor ingest.'
