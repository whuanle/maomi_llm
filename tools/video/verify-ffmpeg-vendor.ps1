[CmdletBinding(PositionalBinding = $false)]
param(
    [switch] $SelfTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-FfmpegVendorCondition
{
    param(
        [Parameter(Mandatory = $true)]
        [bool] $Condition,
        [Parameter(Mandatory = $true)]
        [string] $Message
    )

    if (-not $Condition)
    {
        throw "FFmpeg vendor verification failed: $Message"
    }
}

function Assert-FfmpegVendorExactKeys
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string[]] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ($null -ne $Value -and @($Value.PSObject.Properties).Count -gt 0) "$Context must be a JSON object."
    [string[]] $actual = @($Value.PSObject.Properties | Where-Object MemberType -eq 'NoteProperty' | ForEach-Object Name)
    Assert-FfmpegVendorCondition ($actual.Count -eq $Expected.Count) "$Context has an unexpected property count."

    foreach ($key in $actual)
    {
        Assert-FfmpegVendorCondition ($Expected -ccontains $key) "$Context contains unexpected property '$key'."
    }

    foreach ($key in $Expected)
    {
        Assert-FfmpegVendorCondition ($actual -ccontains $key) "$Context is missing exact property '$key'."
    }
}

function Assert-FfmpegVendorString
{
    param(
        [AllowNull()]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ($Value -is [string] -and -not [string]::IsNullOrWhiteSpace([string] $Value)) "$Context must be a non-empty string."
}

function Assert-FfmpegVendorNumber
{
    param(
        [AllowNull()]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $numericTypes = @([byte], [sbyte], [short], [ushort], [int], [uint], [long], [ulong])
    Assert-FfmpegVendorCondition ($null -ne $Value -and $numericTypes -contains $Value.GetType()) "$Context must be an integer."
}

function Assert-FfmpegVendorArray
{
    param(
        [AllowNull()]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ($null -ne $Value -and $Value -is [array]) "$Context must be a JSON array."
}

function Assert-FfmpegVendorHash
{
    param(
        [AllowNull()]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Context,
        [switch] $AllowZero
    )

    Assert-FfmpegVendorString -Value $Value -Context $Context
    $hash = [string] $Value
    Assert-FfmpegVendorCondition ($hash.Length -eq 64 -and $hash -cmatch '^[0-9A-F]{64}$') "$Context must be an uppercase SHA-256 string."
    if (-not $AllowZero)
    {
        Assert-FfmpegVendorCondition ($hash -cne ('0' * 64)) "$Context cannot be the zero placeholder."
    }
}

function Assert-FfmpegVendorJsonHasNoDuplicateKeys
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Json
    )

    function Visit-FfmpegVendorJsonElement
    {
        param(
            [Parameter(Mandatory = $true)]
            [Text.Json.JsonElement] $Element,
            [Parameter(Mandatory = $true)]
            [string] $Path
        )

        if ($Element.ValueKind -eq [Text.Json.JsonValueKind]::Object)
        {
            $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
            foreach ($property in $Element.EnumerateObject())
            {
                Assert-FfmpegVendorCondition ($seen.Add($property.Name)) "$Path has duplicate JSON property '$($property.Name)'."
                Visit-FfmpegVendorJsonElement -Element $property.Value -Path "$Path.$($property.Name)"
            }
        }
        elseif ($Element.ValueKind -eq [Text.Json.JsonValueKind]::Array)
        {
            $index = 0
            foreach ($item in $Element.EnumerateArray())
            {
                Visit-FfmpegVendorJsonElement -Element $item -Path "$Path[$index]"
                $index++
            }
        }
    }

    $document = [Text.Json.JsonDocument]::Parse($Json)
    try
    {
        Visit-FfmpegVendorJsonElement -Element $document.RootElement -Path '$'
    }
    finally
    {
        $document.Dispose()
    }
}

function Assert-FfmpegVendorIdentityText
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Text,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    if ($Text -cmatch '(?im)["'']?packageVersion["'']?\s*[:=]')
    {
        throw "FFmpeg vendor verification failed: $Context contains a forbidden packageVersion key."
    }

    $packageId = 'Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $escapedPackageId = [regex]::Escape($packageId)
    $semanticVersion = '[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?'
    [string[]] $packageVersionPatterns = @(
        "(?is)(?:NuGet\s+)?package\s+[^A-Za-z0-9]{0,16}$escapedPackageId[^A-Za-z0-9]{0,32}version[^A-Za-z0-9]{0,8}(?:v)?$semanticVersion",
        "(?is)$escapedPackageId[^A-Za-z0-9]{0,24}version[^A-Za-z0-9]{0,8}(?:v)?$semanticVersion",
        "(?is)\bpackage\s+[^A-Za-z0-9]{0,16}$escapedPackageId[^A-Za-z0-9]{0,12}(?:v)?$semanticVersion"
    )
    foreach ($pattern in $packageVersionPatterns)
    {
        if ([regex]::IsMatch($Text, $pattern, [Text.RegularExpressions.RegexOptions]::None))
        {
            throw "FFmpeg vendor verification failed: $Context contains a concrete NuGet package-version phrase for '$packageId'."
        }
    }
}

function Assert-FfmpegVendorSafeRelativePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [string] $Context = 'Path'
    )

    Assert-FfmpegVendorString -Value $Path -Context $Context
    Assert-FfmpegVendorCondition (-not $Path.Contains('\')) "$Context must use forward slashes."
    Assert-FfmpegVendorCondition (-not $Path.StartsWith('/')) "$Context must be relative."
    Assert-FfmpegVendorCondition (-not $Path.EndsWith('/')) "$Context cannot end with a slash."
    Assert-FfmpegVendorCondition (-not [IO.Path]::IsPathRooted($Path)) "$Context must be relative."
    Assert-FfmpegVendorCondition (-not $Path.Contains(':')) "$Context cannot contain a drive or URI scheme."
    Assert-FfmpegVendorCondition ($Path.IndexOfAny([char[]] @('*', '?', '[', ']')) -lt 0) "$Context cannot contain wildcard syntax."
    Assert-FfmpegVendorCondition (-not $Path.Contains('//')) "$Context cannot contain empty segments."

    foreach ($segment in $Path.Split('/'))
    {
        Assert-FfmpegVendorCondition ($segment -cnotin @('', '.', '..')) "$Context contains an unsafe segment."
    }
}

function Assert-FfmpegVendorArchivePathSafe
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [bool] $IsDirectory = $false
    )

    Assert-FfmpegVendorString -Value $Path -Context 'ZIP member path'
    $pathToCheck = $Path
    if ($IsDirectory -and $pathToCheck.EndsWith('/'))
    {
        $pathToCheck = $pathToCheck.Substring(0, $pathToCheck.Length - 1)
    }
    Assert-FfmpegVendorSafeRelativePath -Path $pathToCheck -Context 'ZIP member path'
}

function Assert-FfmpegVendorNoReparsePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    $item = Get-Item -LiteralPath $fullPath -Force
    while ($null -ne $item)
    {
        $attributes = [IO.FileAttributes] $item.Attributes
        Assert-FfmpegVendorCondition (($attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0) "Reparse point is not allowed at '$($item.FullName)'."
        if ($null -ne $item.LinkType -and $item.LinkType -ne '')
        {
            throw "FFmpeg vendor verification failed: link is not allowed at '$($item.FullName)'."
        }

        $parentPath = [IO.Path]::GetDirectoryName($item.FullName)
        if ([string]::IsNullOrEmpty($parentPath) -or $parentPath -ceq $item.FullName)
        {
            break
        }
        $item = Get-Item -LiteralPath $parentPath -Force
    }
}

function Assert-FfmpegVendorNoReparseDestination
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    $current = [IO.Path]::GetFullPath($Path)
    while ($true)
    {
        $item = Get-Item -LiteralPath $current -Force -ErrorAction SilentlyContinue
        if ($null -ne $item)
        {
            Assert-FfmpegVendorNoReparsePath -Path $item.FullName
            return
        }

        $parent = [IO.Path]::GetDirectoryName($current)
        Assert-FfmpegVendorCondition (-not [string]::IsNullOrEmpty($parent) -and $parent -cne $current) "Destination '$Path' has no existing ancestor."
        $current = $parent
    }
}

function Assert-FfmpegVendorPathContained
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    $fullRoot = [IO.Path]::GetFullPath($BoundaryRoot)
    $relative = [IO.Path]::GetRelativePath($fullRoot, $fullPath)
    $outside = [IO.Path]::IsPathRooted($relative) -or
        $relative -ceq '..' -or
        $relative.StartsWith('..' + [IO.Path]::DirectorySeparatorChar, [StringComparison]::Ordinal) -or
        $relative.StartsWith('..' + [IO.Path]::AltDirectorySeparatorChar, [StringComparison]::Ordinal)
    Assert-FfmpegVendorCondition (-not $outside) "$Context path '$fullPath' escapes mutation boundary '$fullRoot'."
}

# These pathname checks enforce containment and reject existing reparses immediately around mutations.
# They do not claim handle-atomic protection against arbitrary concurrent malicious rename actors.
function Assert-FfmpegVendorMutationPath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorPathContained -Path $Path -BoundaryRoot $BoundaryRoot -Context $Context
    Assert-FfmpegVendorNoReparseDestination -Path ([IO.Path]::GetFullPath($BoundaryRoot))
    Assert-FfmpegVendorNoReparseDestination -Path ([IO.Path]::GetFullPath($Path))
}

function New-FfmpegVendorSafeDirectory
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor directory creation'
    [IO.Directory]::CreateDirectory($fullPath) | Out-Null
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor directory creation'
    return $fullPath
}

function Assert-FfmpegVendorExactDirectoryEntries
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string[]] $ExpectedNames,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorNoReparsePath -Path $Path
    [string[]] $actualNames = @(Get-ChildItem -LiteralPath $Path -Force | ForEach-Object Name)
    Assert-FfmpegVendorExactStringSet -Actual $actualNames -Expected $ExpectedNames -Context $Context
    foreach ($entry in Get-ChildItem -LiteralPath $Path -Force)
    {
        Assert-FfmpegVendorNoReparsePath -Path $entry.FullName
    }
}

function Assert-FfmpegVendorExactStringSet
{
    param(
        [AllowEmptyCollection()]
        [string[]] $Actual,
        [AllowEmptyCollection()]
        [string[]] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $actualValues = @($Actual)
    $expectedValues = @($Expected)
    Assert-FfmpegVendorCondition ($actualValues.Count -eq $expectedValues.Count) "$Context has missing or extra entries."
    foreach ($value in $expectedValues)
    {
        Assert-FfmpegVendorCondition (@($actualValues | Where-Object { $_ -ceq $value }).Count -eq 1) "$Context is missing exact entry '$value' or has duplicate/case alias."
    }
}

function Assert-FfmpegVendorExactStringSequence
{
    param(
        [AllowEmptyCollection()]
        [string[]] $Actual,
        [AllowEmptyCollection()]
        [string[]] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $actualValues = @($Actual)
    $expectedValues = @($Expected)
    Assert-FfmpegVendorCondition ($actualValues.Count -eq $expectedValues.Count) "$Context has a different count."
    for ($index = 0; $index -lt $expectedValues.Count; $index++)
    {
        Assert-FfmpegVendorCondition ($actualValues[$index] -ceq $expectedValues[$index]) "$Context differs at index $index."
    }
}

function ConvertTo-FfmpegVendorCanonicalLfBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $sawLf = $false
    $sawCrLf = $false
    $crLfCount = 0
    for ($index = 0; $index -lt $Bytes.Length; $index++)
    {
        if ($Bytes[$index] -eq 13)
        {
            Assert-FfmpegVendorCondition ($index + 1 -lt $Bytes.Length -and $Bytes[$index + 1] -eq 10) "$Context contains a bare CR line ending."
            $sawCrLf = $true
            $crLfCount++
            $index++
        }
        elseif ($Bytes[$index] -eq 10)
        {
            $sawLf = $true
        }
    }
    Assert-FfmpegVendorCondition (-not ($sawLf -and $sawCrLf)) "$Context mixes LF and CRLF line endings."
    if ($crLfCount -eq 0)
    {
        return $Bytes
    }

    [byte[]] $canonical = [byte[]]::new($Bytes.Length - $crLfCount)
    $destination = 0
    for ($index = 0; $index -lt $Bytes.Length; $index++)
    {
        if ($Bytes[$index] -ne 13)
        {
            $canonical[$destination] = $Bytes[$index]
            $destination++
        }
    }
    return $canonical
}

function Assert-FfmpegVendorCanonicalTextHash
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [long] $Length,
        [Parameter(Mandatory = $true)]
        [string] $Sha256,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $Bytes -Context $Context
    Assert-FfmpegVendorCondition ($canonical.LongLength -eq $Length) "$Context has canonical length $($canonical.LongLength), expected $Length."
    $actualHash = Get-FfmpegVendorSha256 -Bytes $canonical
    Assert-FfmpegVendorCondition ($actualHash -ceq $Sha256) "$Context has canonical SHA-256 $actualHash, expected $Sha256."
    return $canonical
}

function Read-FfmpegVendorArchiveEntryAllowlist
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot
    )

    $path = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath $Lock.archive.entryAllowlist.path
    Assert-FfmpegVendorCondition ([IO.File]::Exists($path)) 'Archive entry allowlist is missing.'
    Assert-FfmpegVendorNoReparsePath -Path $path
    [byte[]] $bytes = [IO.File]::ReadAllBytes($path)
    Assert-FfmpegVendorCondition (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) 'Archive entry allowlist cannot have a UTF-8 BOM.'
    $bytes = Assert-FfmpegVendorCanonicalTextHash -Bytes $bytes -Length $Lock.archive.entryAllowlist.length -Sha256 $Lock.archive.entryAllowlist.sha256 -Context 'Archive entry allowlist'
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($bytes)
    Assert-FfmpegVendorCondition ($text.EndsWith("`n")) 'Archive entry allowlist must end with LF.'
    [string[]] $entries = @($text.Substring(0, $text.Length - 1).Split("`n"))
    Assert-FfmpegVendorCondition ($entries.Count -eq $Lock.archive.entryAllowlist.entryCount) 'Archive entry allowlist entry count does not match the lock.'
    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $folded = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($entry in $entries)
    {
        $isDirectory = $entry.EndsWith('/')
        Assert-FfmpegVendorArchivePathSafe -Path $entry -IsDirectory $isDirectory
        Assert-FfmpegVendorCondition ($seen.Add($entry)) "Archive entry allowlist has exact duplicate '$entry'."
        Assert-FfmpegVendorCondition ($folded.Add($entry)) "Archive entry allowlist has a case-alias duplicate '$entry'."
        $memberPath = $entry.TrimEnd('/')
        Assert-FfmpegVendorCondition ($memberPath -ceq $Lock.archive.rootEntry -or $memberPath.StartsWith($Lock.archive.rootEntry + '/', [StringComparison]::Ordinal)) "Archive entry allowlist member escapes approved root: '$entry'."
    }
    return $entries
}

function Assert-FfmpegVendorArchiveEntries
{
    param(
        [AllowEmptyCollection()]
        [string[]] $Actual,
        [Parameter(Mandatory = $true)]
        [string[]] $Expected
    )

    $actualValues = @($Actual)
    $expectedValues = @($Expected)
    Assert-FfmpegVendorCondition ($actualValues.Count -eq $expectedValues.Count) "ZIP entry list has $($actualValues.Count) entries, expected $($expectedValues.Count)."
    for ($index = 0; $index -lt $expectedValues.Count; $index++)
    {
        Assert-FfmpegVendorCondition ($actualValues[$index] -ceq $expectedValues[$index]) "ZIP entry list differs at index ${index}: '$($actualValues[$index])' != '$($expectedValues[$index])'."
    }
}

function Get-FfmpegVendorSha256
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes
    )

    $sha = [Security.Cryptography.SHA256]::Create()
    try
    {
        return [Convert]::ToHexString($sha.ComputeHash($Bytes))
    }
    finally
    {
        $sha.Dispose()
    }
}

function Get-FfmpegVendorFileHash
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    Assert-FfmpegVendorNoReparsePath -Path $Path
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
    $sha = [Security.Cryptography.SHA256]::Create()
    try
    {
        return [Convert]::ToHexString($sha.ComputeHash($stream))
    }
    finally
    {
        $sha.Dispose()
        $stream.Dispose()
    }
}

function Assert-FfmpegVendorFileHash
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [long] $Length,
        [Parameter(Mandatory = $true)]
        [string] $Sha256,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ([IO.File]::Exists($Path)) "$Context is missing at '$Path'."
    $item = Get-Item -LiteralPath $Path -Force
    Assert-FfmpegVendorCondition ($item.Length -eq $Length) "$Context has length $($item.Length), expected $Length."
    $actualHash = Get-FfmpegVendorFileHash -Path $Path
    Assert-FfmpegVendorCondition ($actualHash -ceq $Sha256) "$Context has SHA-256 $actualHash, expected $Sha256."
}

function Assert-FfmpegVendorLocalDrivePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    $pathRoot = [IO.Path]::GetPathRoot($Path)
    Assert-FfmpegVendorCondition (-not [string]::IsNullOrEmpty($pathRoot) -and $pathRoot -cmatch '^[A-Za-z]:[\\/]$') "Vendor ZIP input '$Path' does not resolve to a drive-backed path."
    $driveName = $pathRoot.Substring(0, 1)
    $powerShellDrive = Get-PSDrive -Name $driveName -PSProvider FileSystem -ErrorAction SilentlyContinue
    Assert-FfmpegVendorCondition ($null -ne $powerShellDrive) "Vendor ZIP input drive '$driveName`:' is not a PowerShell filesystem drive."
    [string] $powerShellRoot = $powerShellDrive.Root
    Assert-FfmpegVendorCondition (-not $powerShellRoot.StartsWith('\')) "Vendor ZIP input drive '$driveName`:' is mapped to network storage."
    [string] $displayRoot = $powerShellDrive.DisplayRoot
    if (-not [string]::IsNullOrWhiteSpace($displayRoot))
    {
        Assert-FfmpegVendorCondition (-not $displayRoot.StartsWith('\')) "Vendor ZIP input drive '$driveName`:' is mapped to network storage."
    }

    $driveInfo = [IO.DriveInfo]::new($pathRoot)
    Assert-FfmpegVendorCondition ($driveInfo.DriveType -ne [IO.DriveType]::Network) "Vendor ZIP input drive '$driveName`:' is a mapped network drive."
    Assert-FfmpegVendorCondition ($driveInfo.DriveType -notin @([IO.DriveType]::Unknown, [IO.DriveType]::NoRootDirectory)) "Vendor ZIP input drive '$driveName`:' is not a local filesystem drive."
}

function Resolve-FfmpegVendorLocalZipInput
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath
    )

    Assert-FfmpegVendorString -Value $ZipPath -Context 'Vendor ZIP input'
    Assert-FfmpegVendorCondition ($ZipPath.IndexOfAny([char[]] @('*', '?', '[', ']')) -lt 0) 'Vendor ZIP input cannot contain wildcard syntax.'
    Assert-FfmpegVendorCondition (-not $ZipPath.StartsWith('\')) 'Vendor ZIP input cannot be UNC or network-rooted.'

    $candidate = $ZipPath
    $driveRelative = $ZipPath -cmatch '^[A-Za-z]:(?![\\/])'
    Assert-FfmpegVendorCondition (-not $driveRelative) 'Vendor ZIP input cannot be drive-relative.'
    $looksLikeDrivePath = $ZipPath -cmatch '^[A-Za-z]:[\\/]'
    $looksLikeUri = $ZipPath -cmatch '^[A-Za-z][A-Za-z0-9+.-]*:' -and -not $looksLikeDrivePath
    if ($looksLikeUri)
    {
        [Uri] $uri = $null
        Assert-FfmpegVendorCondition ([Uri]::TryCreate($ZipPath, [UriKind]::Absolute, [ref] $uri)) 'Vendor ZIP input URI is malformed.'
        Assert-FfmpegVendorCondition ($uri.Scheme -ceq 'file') 'Vendor ZIP input must be a local file path.'
        Assert-FfmpegVendorCondition ($uri.OriginalString.StartsWith('file:///', [StringComparison]::OrdinalIgnoreCase)) 'Vendor ZIP input must be an absolute local file URI.'
        Assert-FfmpegVendorCondition ($uri.IsFile -and -not $uri.IsUnc -and [string]::IsNullOrEmpty($uri.Host) -and [string]::IsNullOrEmpty($uri.UserInfo)) 'Vendor ZIP input must be a local file URI without a host.'
        Assert-FfmpegVendorCondition ([string]::IsNullOrEmpty($uri.Query) -and [string]::IsNullOrEmpty($uri.Fragment)) 'Vendor ZIP input file URI cannot contain a query or fragment.'
        $candidate = $uri.LocalPath
    }

    $resolved = Resolve-Path -LiteralPath $candidate -ErrorAction Stop
    Assert-FfmpegVendorCondition ($resolved.Provider.Name -ceq 'FileSystem') 'Vendor ZIP input must resolve through the filesystem provider.'
    $path = $resolved.ProviderPath
    Assert-FfmpegVendorCondition (-not $path.StartsWith('\')) 'Vendor ZIP input cannot resolve to UNC or network storage.'
    Assert-FfmpegVendorLocalDrivePath -Path $path
    Assert-FfmpegVendorCondition ([IO.File]::Exists($path)) "Vendor ZIP input '$path' is not a file."
    Assert-FfmpegVendorNoReparsePath -Path $path
    return $path
}

function Get-FfmpegVendorExactCasePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Root,
        [Parameter(Mandatory = $true)]
        [string] $RelativePath
    )

    Assert-FfmpegVendorSafeRelativePath -Path $RelativePath -Context "Relative path '$RelativePath'"
    $current = [IO.Path]::GetFullPath($Root)
    Assert-FfmpegVendorCondition ([IO.Directory]::Exists($current)) "Root '$current' does not exist."
    $segments = $RelativePath.Split('/')
    for ($index = 0; $index -lt $segments.Count; $index++)
    {
        $segment = $segments[$index]
        $matches = @(Get-ChildItem -LiteralPath $current -Force | Where-Object { $_.Name -ceq $segment })
        Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Case-sensitive path '$RelativePath' is missing at '$segment'."
        $current = $matches[0].FullName
        Assert-FfmpegVendorNoReparsePath -Path $current
        if ($index -lt $segments.Count - 1)
        {
            Assert-FfmpegVendorCondition ($matches[0].PSIsContainer) "Path '$RelativePath' traverses a non-directory segment."
        }
    }
    return $current
}

function Assert-FfmpegVendorLockSchema
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorExactKeys -Value $Lock -Expected @('schemaVersion', 'profile', 'archive', 'identity', 'libraries', 'capabilities', 'abi', 'legal', 'generated') -Context 'lock'
    Assert-FfmpegVendorNumber -Value $Lock.schemaVersion -Context 'lock.schemaVersion'
    Assert-FfmpegVendorString -Value $Lock.profile -Context 'lock.profile'

    Assert-FfmpegVendorExactKeys -Value $Lock.archive -Expected @('fileName', 'length', 'sha256', 'rootEntry', 'origin', 'entryAllowlist', 'admittedFiles') -Context 'lock.archive'
    Assert-FfmpegVendorString -Value $Lock.archive.fileName -Context 'lock.archive.fileName'
    Assert-FfmpegVendorNumber -Value $Lock.archive.length -Context 'lock.archive.length'
    Assert-FfmpegVendorHash -Value $Lock.archive.sha256 -Context 'lock.archive.sha256'
    Assert-FfmpegVendorString -Value $Lock.archive.rootEntry -Context 'lock.archive.rootEntry'
    Assert-FfmpegVendorExactKeys -Value $Lock.archive.origin -Expected @('publisher', 'releaseUrl', 'downloadUrl') -Context 'lock.archive.origin'
    foreach ($property in @('publisher', 'releaseUrl', 'downloadUrl'))
    {
        Assert-FfmpegVendorString -Value $Lock.archive.origin.$property -Context "lock.archive.origin.$property"
    }
    Assert-FfmpegVendorExactKeys -Value $Lock.archive.entryAllowlist -Expected @('path', 'entryCount', 'length', 'sha256') -Context 'lock.archive.entryAllowlist'
    Assert-FfmpegVendorString -Value $Lock.archive.entryAllowlist.path -Context 'lock.archive.entryAllowlist.path'
    Assert-FfmpegVendorSafeRelativePath -Path $Lock.archive.entryAllowlist.path -Context 'archive entry allowlist path'
    Assert-FfmpegVendorNumber -Value $Lock.archive.entryAllowlist.entryCount -Context 'lock.archive.entryAllowlist.entryCount'
    Assert-FfmpegVendorNumber -Value $Lock.archive.entryAllowlist.length -Context 'lock.archive.entryAllowlist.length'
    Assert-FfmpegVendorHash -Value $Lock.archive.entryAllowlist.sha256 -Context 'lock.archive.entryAllowlist.sha256'
    Assert-FfmpegVendorArray -Value $Lock.archive.admittedFiles -Context 'lock.archive.admittedFiles'
    foreach ($file in $Lock.archive.admittedFiles)
    {
        Assert-FfmpegVendorExactKeys -Value $file -Expected @('archivePath', 'destination', 'kind', 'length', 'sha256') -Context 'lock.archive.admittedFiles[]'
        Assert-FfmpegVendorString -Value $file.archivePath -Context 'archivePath'
        Assert-FfmpegVendorString -Value $file.destination -Context 'destination'
        Assert-FfmpegVendorString -Value $file.kind -Context 'kind'
        Assert-FfmpegVendorNumber -Value $file.length -Context 'admitted file length'
        Assert-FfmpegVendorHash -Value $file.sha256 -Context 'admitted file sha256'
    }

    Assert-FfmpegVendorExactKeys -Value $Lock.identity -Expected @('ffmpegVersion', 'buildIdentity', 'tag', 'sourceRevision', 'sourceRevisionShort', 'commitsAfterTag', 'buildTimestamp', 'buildDateUtc', 'architecture', 'linkage', 'spdxLicense', 'configurationSha256') -Context 'lock.identity'
    foreach ($property in @('ffmpegVersion', 'buildIdentity', 'tag', 'sourceRevision', 'sourceRevisionShort', 'buildDateUtc', 'architecture', 'linkage', 'spdxLicense'))
    {
        Assert-FfmpegVendorString -Value $Lock.identity.$property -Context "lock.identity.$property"
    }
    foreach ($property in @('commitsAfterTag', 'buildTimestamp'))
    {
        Assert-FfmpegVendorNumber -Value $Lock.identity.$property -Context "lock.identity.$property"
    }
    Assert-FfmpegVendorHash -Value $Lock.identity.configurationSha256 -Context 'lock.identity.configurationSha256'

    Assert-FfmpegVendorArray -Value $Lock.libraries -Context 'lock.libraries'
    foreach ($library in $Lock.libraries)
    {
        Assert-FfmpegVendorExactKeys -Value $library -Expected @('fileName', 'abiMajor', 'apiVersion', 'pe', 'imports', 'vendoredDependencies', 'requiredExports', 'forbiddenExports') -Context 'lock.libraries[]'
        Assert-FfmpegVendorString -Value $library.fileName -Context 'library.fileName'
        Assert-FfmpegVendorNumber -Value $library.abiMajor -Context 'library.abiMajor'
        Assert-FfmpegVendorExactKeys -Value $library.apiVersion -Expected @('major', 'minor', 'micro', 'packed') -Context 'library.apiVersion'
        foreach ($property in @('major', 'minor', 'micro', 'packed'))
        {
            Assert-FfmpegVendorNumber -Value $library.apiVersion.$property -Context "library.apiVersion.$property"
        }
        Assert-FfmpegVendorExactKeys -Value $library.pe -Expected @('machine', 'optionalMagic', 'imageBase', 'subsystem', 'characteristics', 'dllCharacteristics', 'timestamp', 'exportCount') -Context 'library.pe'
        foreach ($property in @('machine', 'optionalMagic', 'imageBase', 'subsystem', 'characteristics', 'dllCharacteristics', 'timestamp', 'exportCount'))
        {
            Assert-FfmpegVendorNumber -Value $library.pe.$property -Context "library.pe.$property"
        }
        foreach ($property in @('imports', 'vendoredDependencies', 'requiredExports', 'forbiddenExports'))
        {
            Assert-FfmpegVendorArray -Value $library.$property -Context "library.$property"
            foreach ($value in $library.$property)
            {
                Assert-FfmpegVendorString -Value $value -Context "library.$property[]"
            }
        }
    }

    Assert-FfmpegVendorExactKeys -Value $Lock.capabilities -Expected @('configuration', 'requiredMarkers') -Context 'lock.capabilities'
    Assert-FfmpegVendorExactKeys -Value $Lock.capabilities.configuration -Expected @('library', 'sha256', 'text', 'requiredTokens', 'forbiddenTokens') -Context 'lock.capabilities.configuration'
    Assert-FfmpegVendorString -Value $Lock.capabilities.configuration.library -Context 'configuration.library'
    Assert-FfmpegVendorHash -Value $Lock.capabilities.configuration.sha256 -Context 'configuration.sha256'
    Assert-FfmpegVendorString -Value $Lock.capabilities.configuration.text -Context 'configuration.text'
    foreach ($property in @('requiredTokens', 'forbiddenTokens'))
    {
        Assert-FfmpegVendorArray -Value $Lock.capabilities.configuration.$property -Context "configuration.$property"
        foreach ($token in $Lock.capabilities.configuration.$property)
        {
            Assert-FfmpegVendorString -Value $token -Context "configuration.$property[]"
        }
    }
    Assert-FfmpegVendorArray -Value $Lock.capabilities.requiredMarkers -Context 'lock.capabilities.requiredMarkers'
    foreach ($marker in $Lock.capabilities.requiredMarkers)
    {
        Assert-FfmpegVendorExactKeys -Value $marker -Expected @('library', 'tokens') -Context 'requiredMarkers[]'
        Assert-FfmpegVendorString -Value $marker.library -Context 'marker.library'
        Assert-FfmpegVendorArray -Value $marker.tokens -Context 'marker.tokens'
        foreach ($token in $marker.tokens)
        {
            Assert-FfmpegVendorString -Value $token -Context 'marker.tokens[]'
        }
    }

    Assert-FfmpegVendorExactKeys -Value $Lock.abi -Expected @('callingConvention', 'pointerSize', 'types', 'enums', 'constants') -Context 'lock.abi'
    Assert-FfmpegVendorString -Value $Lock.abi.callingConvention -Context 'abi.callingConvention'
    Assert-FfmpegVendorNumber -Value $Lock.abi.pointerSize -Context 'abi.pointerSize'
    Assert-FfmpegVendorArray -Value $Lock.abi.types -Context 'abi.types'
    foreach ($type in $Lock.abi.types)
    {
        Assert-FfmpegVendorExactKeys -Value $type -Expected @('name', 'size', 'alignment', 'fields') -Context 'abi.types[]'
        Assert-FfmpegVendorString -Value $type.name -Context 'abi.type.name'
        Assert-FfmpegVendorNumber -Value $type.size -Context 'abi.type.size'
        Assert-FfmpegVendorNumber -Value $type.alignment -Context 'abi.type.alignment'
        Assert-FfmpegVendorArray -Value $type.fields -Context 'abi.type.fields'
        foreach ($field in $type.fields)
        {
            Assert-FfmpegVendorExactKeys -Value $field -Expected @('name', 'offset') -Context 'abi.type.fields[]'
            Assert-FfmpegVendorString -Value $field.name -Context 'abi.field.name'
            Assert-FfmpegVendorNumber -Value $field.offset -Context 'abi.field.offset'
        }
    }
    Assert-FfmpegVendorArray -Value $Lock.abi.enums -Context 'abi.enums'
    foreach ($enum in $Lock.abi.enums)
    {
        Assert-FfmpegVendorExactKeys -Value $enum -Expected @('name', 'underlyingType', 'members') -Context 'abi.enums[]'
        Assert-FfmpegVendorString -Value $enum.name -Context 'abi.enum.name'
        Assert-FfmpegVendorString -Value $enum.underlyingType -Context 'abi.enum.underlyingType'
        Assert-FfmpegVendorArray -Value $enum.members -Context 'abi.enum.members'
        foreach ($member in $enum.members)
        {
            Assert-FfmpegVendorExactKeys -Value $member -Expected @('name', 'value') -Context 'abi.enum.members[]'
            Assert-FfmpegVendorString -Value $member.name -Context 'abi.enum.member.name'
            Assert-FfmpegVendorNumber -Value $member.value -Context 'abi.enum.member.value'
        }
    }
    Assert-FfmpegVendorArray -Value $Lock.abi.constants -Context 'abi.constants'
    foreach ($constant in $Lock.abi.constants)
    {
        Assert-FfmpegVendorExactKeys -Value $constant -Expected @('name', 'type', 'value') -Context 'abi.constants[]'
        Assert-FfmpegVendorString -Value $constant.name -Context 'abi.constant.name'
        Assert-FfmpegVendorString -Value $constant.type -Context 'abi.constant.type'
        Assert-FfmpegVendorNumber -Value $constant.value -Context 'abi.constant.value'
    }

    Assert-FfmpegVendorExactKeys -Value $Lock.legal -Expected @('paths', 'files', 'copyright', 'source', 'offer') -Context 'lock.legal'
    Assert-FfmpegVendorArray -Value $Lock.legal.paths -Context 'legal.paths'
    Assert-FfmpegVendorArray -Value $Lock.legal.files -Context 'legal.files'
    foreach ($path in $Lock.legal.paths)
    {
        Assert-FfmpegVendorString -Value $path -Context 'legal.paths[]'
        Assert-FfmpegVendorSafeRelativePath -Path $path -Context 'legal path'
    }
    foreach ($file in $Lock.legal.files)
    {
        Assert-FfmpegVendorExactKeys -Value $file -Expected @('path', 'length', 'sha256') -Context 'legal.files[]'
        Assert-FfmpegVendorString -Value $file.path -Context 'legal.files.path'
        Assert-FfmpegVendorNumber -Value $file.length -Context 'legal.files.length'
        Assert-FfmpegVendorHash -Value $file.sha256 -Context 'legal.files.sha256' -AllowZero
    }
    Assert-FfmpegVendorExactKeys -Value $Lock.legal.copyright -Expected @('owner', 'years') -Context 'legal.copyright'
    Assert-FfmpegVendorString -Value $Lock.legal.copyright.owner -Context 'legal.copyright.owner'
    Assert-FfmpegVendorString -Value $Lock.legal.copyright.years -Context 'legal.copyright.years'
    Assert-FfmpegVendorExactKeys -Value $Lock.legal.source -Expected @('repository', 'revision', 'revisionShort', 'commitUrl', 'snapshotUrl', 'buildIdentity', 'completeness', 'sourceArchiveIncluded', 'limitations') -Context 'legal.source'
    foreach ($property in @('repository', 'revision', 'revisionShort', 'commitUrl', 'snapshotUrl', 'buildIdentity', 'completeness'))
    {
        Assert-FfmpegVendorString -Value $Lock.legal.source.$property -Context "legal.source.$property"
    }
    Assert-FfmpegVendorCondition ($Lock.legal.source.sourceArchiveIncluded -is [bool]) 'legal.source.sourceArchiveIncluded must be boolean.'
    Assert-FfmpegVendorArray -Value $Lock.legal.source.limitations -Context 'legal.source.limitations'
    foreach ($limitation in $Lock.legal.source.limitations)
    {
        Assert-FfmpegVendorString -Value $limitation -Context 'legal.source.limitations[]'
    }
    Assert-FfmpegVendorExactKeys -Value $Lock.legal.offer -Expected @('packageId', 'requestUrl', 'validityYears') -Context 'legal.offer'
    foreach ($property in @('packageId', 'requestUrl'))
    {
        Assert-FfmpegVendorString -Value $Lock.legal.offer.$property -Context "legal.offer.$property"
    }
    Assert-FfmpegVendorNumber -Value $Lock.legal.offer.validityYears -Context 'legal.offer.validityYears'

    Assert-FfmpegVendorExactKeys -Value $Lock.generated -Expected @('abiConstants', 'manifest') -Context 'lock.generated'
    foreach ($property in @('abiConstants', 'manifest'))
    {
        $generated = $Lock.generated.$property
        Assert-FfmpegVendorExactKeys -Value $generated -Expected @('path', 'sha256', 'encoding', 'lineEndings') -Context "generated.$property"
        Assert-FfmpegVendorString -Value $generated.path -Context "generated.$property.path"
        Assert-FfmpegVendorHash -Value $generated.sha256 -Context "generated.$property.sha256" -AllowZero
        Assert-FfmpegVendorString -Value $generated.encoding -Context "generated.$property.encoding"
        Assert-FfmpegVendorString -Value $generated.lineEndings -Context "generated.$property.lineEndings"
    }
}

function Assert-FfmpegVendorApprovedProfile
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorCondition ($Lock.schemaVersion -eq 4) 'Unsupported lock schema version.'
    Assert-FfmpegVendorCondition ($Lock.profile -ceq 'maomi-ffmpeg-win-x64-lgpl-v4') 'Unexpected vendor profile.'
    Assert-FfmpegVendorCondition ($Lock.archive.fileName -ceq 'ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1.zip') 'Unexpected approved ZIP filename.'
    Assert-FfmpegVendorCondition ($Lock.archive.length -eq 55500099) 'Unexpected approved ZIP length.'
    Assert-FfmpegVendorCondition ($Lock.archive.sha256 -ceq 'A5B24188A1A7C3D4A7A1295BD597F35AD5EF7757796E6A8DB1CC1B922FF84E16') 'Unexpected approved ZIP SHA-256.'
    Assert-FfmpegVendorCondition ($Lock.archive.rootEntry -ceq 'ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1') 'Unexpected approved ZIP root entry.'
    Assert-FfmpegVendorCondition ($Lock.archive.origin.publisher -ceq 'FFmpeg-Builds (BtbN)') 'Unexpected approved package publisher.'
    Assert-FfmpegVendorCondition ($Lock.archive.origin.releaseUrl -ceq 'https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2025-03-31-12-55') 'Approved package release URL changed.'
    Assert-FfmpegVendorCondition ($Lock.archive.origin.downloadUrl -ceq 'https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2025-03-31-12-55/ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1.zip') 'Approved package download URL changed.'
    Assert-FfmpegVendorCondition ($Lock.archive.entryAllowlist.path -ceq 'tools/video/ffmpeg-vendor.archive-entries.txt') 'Archive entry allowlist path changed.'
    Assert-FfmpegVendorCondition ($Lock.archive.entryAllowlist.entryCount -eq 224) 'Archive entry allowlist count changed.'
    Assert-FfmpegVendorCondition ($Lock.archive.entryAllowlist.length -eq 17034) 'Archive entry allowlist length changed.'
    Assert-FfmpegVendorCondition ($Lock.archive.entryAllowlist.sha256 -ceq '11BB9624E951E2431683A746B8545F5188C7431B02DB4049DE48528493F19C63') 'Archive entry allowlist SHA-256 changed.'

    $expectedAdmitted = @(
        @('avformat-61.dll', 'runtimes/win-x64/native/avformat-61.dll', 'shared-library', 19631104, '6A7EE7DBCA81A1234BE8E6290D00671F596289823DBB5ED1D5636A8D2025C517'),
        @('avcodec-61.dll', 'runtimes/win-x64/native/avcodec-61.dll', 'shared-library', 62296064, 'D8D62AA7CA0B339C1EB4471B2C90F0B75711A0B6F98BAAB8DA39919A352A4F3B'),
        @('avutil-59.dll', 'runtimes/win-x64/native/avutil-59.dll', 'shared-library', 2802176, '9194AE96CD878D57CF8663848F335E799FEF50E93D3054E43A2156203DFC4A51'),
        @('swscale-8.dll', 'runtimes/win-x64/native/swscale-8.dll', 'shared-library', 703488, '2A11BD8BFF2F4B57B6BFCEB50AA6715E6B6BFA9974FFC7E50E779B8CF176FA33'),
        @('swresample-5.dll', 'runtimes/win-x64/native/swresample-5.dll', 'shared-library', 658944, '31B339FEBBB419E106B3F32E6D0CC9CCB936E051965532780F7E82126BB9EC9C'),
        @('LICENSE.txt', 'notices/LGPL-3.0-or-later.txt', 'license', 7651, 'DA7EABB7BAFDF7D3AE5E9F223AA5BDC1EECE45AC569DC21B3B037520B4464768')
    )
    Assert-FfmpegVendorCondition ($Lock.archive.admittedFiles.Count -eq $expectedAdmitted.Count) 'Approved archive admission count changed.'
    for ($index = 0; $index -lt $expectedAdmitted.Count; $index++)
    {
        $expected = $expectedAdmitted[$index]
        $actual = $Lock.archive.admittedFiles[$index]
        $prefix = if ($expected[2] -ceq 'license') { $Lock.archive.rootEntry + '/' } else { $Lock.archive.rootEntry + '/bin/' }
        Assert-FfmpegVendorCondition ($actual.archivePath -ceq ($prefix + $expected[0])) "Approved admitted archive path changed at index $index."
        Assert-FfmpegVendorCondition ($actual.destination -ceq $expected[1]) "Approved destination changed at index $index."
        Assert-FfmpegVendorCondition ($actual.kind -ceq $expected[2]) "Approved kind changed at index $index."
        Assert-FfmpegVendorCondition ($actual.length -eq $expected[3]) "Approved length changed at index $index."
        Assert-FfmpegVendorCondition ($actual.sha256 -ceq $expected[4]) "Approved SHA-256 changed at index $index."
    }

    $identityValues = [ordered] @{
        ffmpegVersion = '7.1.1'
        buildIdentity = 'n7.1.1-5-g276bd388f3-20250331'
        tag = 'n7.1.1'
        sourceRevision = '276bd388f33b5071799691aee6e0cd99c7133d61'
        sourceRevisionShort = '276bd388f3'
        commitsAfterTag = 5
        buildTimestamp = 1743424474
        buildDateUtc = '2025-03-31T12:34:34Z'
        architecture = 'win-x64'
        linkage = 'shared'
        spdxLicense = 'LGPL-3.0-or-later'
        configurationSha256 = '59B7885BC436F304CF5DD14D0E67BEDCFECF6153E95566817E3659C9BBD22344'
    }
    foreach ($property in $identityValues.Keys)
    {
        Assert-FfmpegVendorCondition ($Lock.identity.$property -ceq $identityValues[$property]) "Approved identity property '$property' changed."
    }

    Assert-FfmpegVendorExactStringSequence -Actual @($Lock.legal.paths) -Expected @('notices/FFMPEG-COPYRIGHT.txt', 'notices/FFMPEG-SOURCE-OFFER.md', 'notices/LGPL-3.0-or-later.txt', 'notices/GPL-3.0-or-later.txt') -Context 'legal path list'
    Assert-FfmpegVendorCondition ($Lock.generated.abiConstants.path -ceq 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Interop/FfmpegAbiConstants.g.cs') 'ABI constants path changed.'
    Assert-FfmpegVendorCondition ($Lock.generated.manifest.path -ceq 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json') 'Vendor manifest path changed.'
    foreach ($generated in @($Lock.generated.abiConstants, $Lock.generated.manifest))
    {
        Assert-FfmpegVendorCondition ($generated.encoding -ceq 'UTF-8-no-BOM') 'Generated encoding changed.'
        Assert-FfmpegVendorCondition ($generated.lineEndings -ceq 'LF') 'Generated line endings changed.'
    }
    Assert-FfmpegVendorCondition ($Lock.legal.source.repository -ceq 'https://git.ffmpeg.org/ffmpeg.git') 'FFmpeg repository identity changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.revision -ceq $Lock.identity.sourceRevision) 'Legal source revision does not match the build identity.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.revisionShort -ceq $Lock.identity.sourceRevisionShort) 'Legal short source revision does not match the build identity.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.commitUrl -ceq 'https://git.ffmpeg.org/gitweb/ffmpeg.git/commit/?id=276bd388f33b5071799691aee6e0cd99c7133d61') 'FFmpeg source commit URL changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.snapshotUrl -ceq 'https://git.ffmpeg.org/gitweb/ffmpeg.git/snapshot/276bd388f33b5071799691aee6e0cd99c7133d61.tar.gz') 'FFmpeg source snapshot URL changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.buildIdentity -ceq $Lock.identity.buildIdentity) 'Legal build identity does not match the binary identity.'
    Assert-FfmpegVendorCondition ($Lock.legal.source.completeness -ceq 'corresponding-source-offered-on-request') 'Legal completeness status changed.'
    Assert-FfmpegVendorCondition (-not $Lock.legal.source.sourceArchiveIncluded) 'The archive must not falsely claim to include corresponding source.'
    Assert-FfmpegVendorCondition ($Lock.legal.copyright.owner -ceq 'FFmpeg Project developers and contributors') 'Copyright owner changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.copyright.years -ceq '2000-2025') 'Copyright years changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.offer.packageId -ceq 'Maomi.LLM.Runtime.Vision.Video.FFmpeg') 'Source-offer package ID changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.offer.requestUrl -ceq 'https://github.com/whuanle/maomi_llm/issues') 'Source-offer request URL changed.'
    Assert-FfmpegVendorCondition ($Lock.legal.offer.validityYears -eq 3) 'Source offer must remain valid for three years.'
}

function Read-FfmpegVendorLock
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    Assert-FfmpegVendorCondition ([IO.File]::Exists($Path)) "Vendor lock is missing at '$Path'."
    Assert-FfmpegVendorNoReparsePath -Path $Path
    [byte[]] $bytes = [IO.File]::ReadAllBytes($Path)
    Assert-FfmpegVendorCondition ($bytes.Length -gt 0) 'Vendor lock is empty.'
    Assert-FfmpegVendorCondition (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) 'Vendor lock cannot have a UTF-8 BOM.'
    $bytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bytes -Context 'Vendor lock JSON'
    $utf8 = [Text.UTF8Encoding]::new($false, $true)
    $json = $utf8.GetString($bytes)
    Assert-FfmpegVendorIdentityText -Text $json -Context 'Vendor lock JSON'
    Assert-FfmpegVendorJsonHasNoDuplicateKeys -Json $json
    $lock = ConvertFrom-Json -InputObject $json -Depth 100 -DateKind String
    Assert-FfmpegVendorLockSchema -Lock $lock
    Assert-FfmpegVendorApprovedProfile -Lock $lock
    return $lock
}

function Read-FfmpegVendorUInt16
{
    param([byte[]] $Bytes, [int] $Offset, [string] $Context)
    Assert-FfmpegVendorCondition ($Offset -ge 0 -and $Offset + 2 -le $Bytes.Length) "$Context is truncated."
    return [BitConverter]::ToUInt16($Bytes, $Offset)
}

function Read-FfmpegVendorUInt32
{
    param([byte[]] $Bytes, [int] $Offset, [string] $Context)
    Assert-FfmpegVendorCondition ($Offset -ge 0 -and $Offset + 4 -le $Bytes.Length) "$Context is truncated."
    return [BitConverter]::ToUInt32($Bytes, $Offset)
}

function Read-FfmpegVendorUInt64
{
    param([byte[]] $Bytes, [int] $Offset, [string] $Context)
    Assert-FfmpegVendorCondition ($Offset -ge 0 -and $Offset + 8 -le $Bytes.Length) "$Context is truncated."
    return [BitConverter]::ToUInt64($Bytes, $Offset)
}

function Read-FfmpegVendorAsciiZ
{
    param([byte[]] $Bytes, [int] $Offset, [string] $Context, [int] $Limit = 4096)
    Assert-FfmpegVendorCondition ($Offset -ge 0 -and $Offset -lt $Bytes.Length) "$Context offset is outside the image."
    $end = $Offset
    $maximum = [Math]::Min($Bytes.Length, $Offset + $Limit)
    while ($end -lt $maximum -and $Bytes[$end] -ne 0)
    {
        $end++
    }
    Assert-FfmpegVendorCondition ($end -lt $maximum) "$Context is not NUL terminated within $Limit bytes."
    Assert-FfmpegVendorCondition ($end -gt $Offset) "$Context is empty."
    return [Text.Encoding]::ASCII.GetString($Bytes, $Offset, $end - $Offset)
}

function ConvertFrom-FfmpegVendorRva
{
    param(
        [Parameter(Mandatory = $true)]
        [uint64] $Rva,
        [Parameter(Mandatory = $true)]
        [object[]] $Sections,
        [Parameter(Mandatory = $true)]
        [uint32] $SizeOfHeaders,
        [Parameter(Mandatory = $true)]
        [long] $FileLength
    )

    if ($Rva -lt $SizeOfHeaders)
    {
        Assert-FfmpegVendorCondition ($Rva -lt $FileLength) "RVA 0x$($Rva.ToString('X')) is outside the file."
        return [int] $Rva
    }

    foreach ($section in $Sections)
    {
        $start = [uint64] $section.VirtualAddress
        $span = [uint64] [Math]::Max([uint32] $section.VirtualSize, [uint32] $section.RawSize)
        if ($Rva -ge $start -and $Rva -lt $start + $span)
        {
            $delta = $Rva - $start
            Assert-FfmpegVendorCondition ($delta -lt $section.RawSize) "RVA 0x$($Rva.ToString('X')) points into unmapped section data."
            $offset = [uint64] $section.PointerToRawData + $delta
            Assert-FfmpegVendorCondition ($offset -lt $FileLength) "RVA 0x$($Rva.ToString('X')) maps outside the file."
            return [int] $offset
        }
    }
    throw "FFmpeg vendor verification failed: RVA 0x$($Rva.ToString('X')) is not mapped by a PE section."
}

function Read-FfmpegVendorPeMetadata
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ($Bytes.Length -ge 64) "$Context is too small for a DOS header."
    Assert-FfmpegVendorCondition ($Bytes[0] -eq 0x4D -and $Bytes[1] -eq 0x5A) "$Context does not begin with MZ."
    $peOffset = [int] (Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset 0x3C -Context "$Context DOS e_lfanew")
    Assert-FfmpegVendorCondition ($peOffset -ge 64 -and $peOffset + 24 -le $Bytes.Length) "$Context has an invalid PE header offset."
    Assert-FfmpegVendorCondition ($Bytes[$peOffset] -eq 0x50 -and $Bytes[$peOffset + 1] -eq 0x45 -and $Bytes[$peOffset + 2] -eq 0 -and $Bytes[$peOffset + 3] -eq 0) "$Context has no PE signature."

    $coff = $peOffset + 4
    $machine = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset $coff -Context "$Context COFF machine"
    $numberOfSections = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset ($coff + 2) -Context "$Context section count"
    $timestamp = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($coff + 4) -Context "$Context timestamp"
    $sizeOfOptionalHeader = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset ($coff + 16) -Context "$Context optional header size"
    $characteristics = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset ($coff + 18) -Context "$Context characteristics"
    Assert-FfmpegVendorCondition ($numberOfSections -gt 0 -and $numberOfSections -le 96) "$Context has an invalid section count."

    $optional = $coff + 20
    Assert-FfmpegVendorCondition ($sizeOfOptionalHeader -ge 112 -and $optional + $sizeOfOptionalHeader -le $Bytes.Length) "$Context has an invalid optional header."
    $optionalMagic = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset $optional -Context "$Context optional magic"
    Assert-FfmpegVendorCondition ($optionalMagic -eq 0x020B) "$Context is not PE32+."
    $imageBase = Read-FfmpegVendorUInt64 -Bytes $Bytes -Offset ($optional + 24) -Context "$Context image base"
    $sizeOfHeaders = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($optional + 60) -Context "$Context size of headers"
    $subsystem = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset ($optional + 68) -Context "$Context subsystem"
    $dllCharacteristics = Read-FfmpegVendorUInt16 -Bytes $Bytes -Offset ($optional + 70) -Context "$Context DLL characteristics"
    $numberOfRvaAndSizes = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($optional + 108) -Context "$Context data directory count"
    Assert-FfmpegVendorCondition ($numberOfRvaAndSizes -ge 14 -and $numberOfRvaAndSizes -le 32) "$Context has an invalid data directory count."
    Assert-FfmpegVendorCondition (112 + [int] $numberOfRvaAndSizes * 8 -le $sizeOfOptionalHeader) "$Context optional data directories are truncated."

    $dataDirectories = @()
    for ($index = 0; $index -lt $numberOfRvaAndSizes; $index++)
    {
        $offset = $optional + 112 + $index * 8
        $dataDirectories += [pscustomobject] @{
            VirtualAddress = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset $offset -Context "$Context data directory $index RVA"
            Size = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($offset + 4) -Context "$Context data directory $index size"
        }
    }
    Assert-FfmpegVendorCondition ($dataDirectories[4].VirtualAddress -eq 0 -and $dataDirectories[4].Size -eq 0) "$Context must not contain a security directory."
    Assert-FfmpegVendorCondition ($dataDirectories[6].VirtualAddress -eq 0 -and $dataDirectories[6].Size -eq 0) "$Context must not contain a debug directory."
    Assert-FfmpegVendorCondition ($dataDirectories[13].VirtualAddress -eq 0 -and $dataDirectories[13].Size -eq 0) "$Context must not use delay imports."

    $sectionTable = $optional + $sizeOfOptionalHeader
    Assert-FfmpegVendorCondition ($sectionTable + $numberOfSections * 40 -le $Bytes.Length) "$Context section table is truncated."
    $sections = @()
    for ($index = 0; $index -lt $numberOfSections; $index++)
    {
        $offset = $sectionTable + $index * 40
        $sections += [pscustomobject] @{
            VirtualSize = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($offset + 8) -Context "$Context section $index virtual size"
            VirtualAddress = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($offset + 12) -Context "$Context section $index virtual address"
            RawSize = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($offset + 16) -Context "$Context section $index raw size"
            PointerToRawData = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($offset + 20) -Context "$Context section $index raw pointer"
        }
    }

    $exports = @()
    $exportDirectory = $dataDirectories[0]
    if ($exportDirectory.VirtualAddress -ne 0)
    {
        $exportOffset = ConvertFrom-FfmpegVendorRva -Rva $exportDirectory.VirtualAddress -Sections $sections -SizeOfHeaders $sizeOfHeaders -FileLength $Bytes.LongLength
        Assert-FfmpegVendorCondition ($exportOffset + 40 -le $Bytes.Length) "$Context export directory is truncated."
        $numberOfNames = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($exportOffset + 24) -Context "$Context export name count"
        $namePointerRva = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($exportOffset + 32) -Context "$Context export names RVA"
        Assert-FfmpegVendorCondition ($numberOfNames -le 10000) "$Context has an unreasonable export count."
        $nameTableOffset = ConvertFrom-FfmpegVendorRva -Rva $namePointerRva -Sections $sections -SizeOfHeaders $sizeOfHeaders -FileLength $Bytes.LongLength
        Assert-FfmpegVendorCondition ($nameTableOffset + [int64] $numberOfNames * 4 -le $Bytes.Length) "$Context export name table is truncated."
        for ($index = 0; $index -lt $numberOfNames; $index++)
        {
            $nameRva = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($nameTableOffset + $index * 4) -Context "$Context export name $index RVA"
            $nameOffset = ConvertFrom-FfmpegVendorRva -Rva $nameRva -Sections $sections -SizeOfHeaders $sizeOfHeaders -FileLength $Bytes.LongLength
            $exports += Read-FfmpegVendorAsciiZ -Bytes $Bytes -Offset $nameOffset -Context "$Context export name $index"
        }
    }

    $imports = @()
    $importDirectory = $dataDirectories[1]
    if ($importDirectory.VirtualAddress -ne 0)
    {
        $importOffset = ConvertFrom-FfmpegVendorRva -Rva $importDirectory.VirtualAddress -Sections $sections -SizeOfHeaders $sizeOfHeaders -FileLength $Bytes.LongLength
        $descriptorCount = 0
        while ($true)
        {
            Assert-FfmpegVendorCondition ($descriptorCount -lt 4096) "$Context has too many import descriptors."
            $descriptorOffset = $importOffset + $descriptorCount * 20
            Assert-FfmpegVendorCondition ($descriptorOffset + 20 -le $Bytes.Length) "$Context import table is truncated."
            $originalFirstThunk = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset $descriptorOffset -Context "$Context import original thunk"
            $nameRva = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($descriptorOffset + 12) -Context "$Context import name RVA"
            $firstThunk = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($descriptorOffset + 16) -Context "$Context import first thunk"
            $importTimestamp = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($descriptorOffset + 4) -Context "$Context import timestamp"
            $forwarderChain = Read-FfmpegVendorUInt32 -Bytes $Bytes -Offset ($descriptorOffset + 8) -Context "$Context import forwarder chain"
            if ($originalFirstThunk -eq 0 -and $nameRva -eq 0 -and $firstThunk -eq 0 -and $importTimestamp -eq 0 -and $forwarderChain -eq 0)
            {
                break
            }
            Assert-FfmpegVendorCondition ($nameRva -ne 0) "$Context has an import descriptor without a name."
            $nameOffset = ConvertFrom-FfmpegVendorRva -Rva $nameRva -Sections $sections -SizeOfHeaders $sizeOfHeaders -FileLength $Bytes.LongLength
            $imports += Read-FfmpegVendorAsciiZ -Bytes $Bytes -Offset $nameOffset -Context "$Context import name $descriptorCount"
            $descriptorCount++
        }
    }

    return [pscustomobject] @{
        Machine = [uint64] $machine
        OptionalMagic = [uint64] $optionalMagic
        ImageBase = $imageBase
        Subsystem = [uint64] $subsystem
        Characteristics = [uint64] $characteristics
        DllCharacteristics = [uint64] $dllCharacteristics
        Timestamp = [uint64] $timestamp
        Exports = @($exports)
        Imports = @($imports)
    }
}

function Test-FfmpegVendorImportIsAllowed
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Import,
        [Parameter(Mandatory = $true)]
        [string[]] $VendoredNames
    )

    if ($VendoredNames -ccontains $Import)
    {
        return $true
    }

    $systemImports = @(
        'ADVAPI32.dll',
        'bcrypt.dll',
        'CFGMGR32.dll',
        'CRYPT32.dll',
        'd2d1.dll',
        'DWrite.dll',
        'GDI32.dll',
        'IPHLPAPI.DLL',
        'KERNEL32.dll',
        'ntdll.dll',
        'ole32.dll',
        'Secur32.dll',
        'SHELL32.dll',
        'USER32.dll',
        'WS2_32.dll',
        'api-ms-win-core-synch-l1-2-0.dll',
        'api-ms-win-crt-convert-l1-1-0.dll',
        'api-ms-win-crt-environment-l1-1-0.dll',
        'api-ms-win-crt-filesystem-l1-1-0.dll',
        'api-ms-win-crt-heap-l1-1-0.dll',
        'api-ms-win-crt-locale-l1-1-0.dll',
        'api-ms-win-crt-math-l1-1-0.dll',
        'api-ms-win-crt-private-l1-1-0.dll',
        'api-ms-win-crt-runtime-l1-1-0.dll',
        'api-ms-win-crt-stdio-l1-1-0.dll',
        'api-ms-win-crt-string-l1-1-0.dll',
        'api-ms-win-crt-time-l1-1-0.dll',
        'api-ms-win-crt-utility-l1-1-0.dll'
    )
    return $systemImports -ccontains $Import
}

function Assert-FfmpegVendorPeMatches
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Library,
        [Parameter(Mandatory = $true)]
        [object] $Metadata,
        [Parameter(Mandatory = $true)]
        [string[]] $VendoredNames
    )

    foreach ($property in @('machine', 'optionalMagic', 'imageBase', 'subsystem', 'characteristics', 'dllCharacteristics', 'timestamp'))
    {
        $metadataProperty = switch ($property)
        {
            'machine' { 'Machine' }
            'optionalMagic' { 'OptionalMagic' }
            'imageBase' { 'ImageBase' }
            'subsystem' { 'Subsystem' }
            'characteristics' { 'Characteristics' }
            'dllCharacteristics' { 'DllCharacteristics' }
            'timestamp' { 'Timestamp' }
        }
        Assert-FfmpegVendorCondition ($Metadata.$metadataProperty -eq $Library.pe.$property) "PE $property changed for '$($Library.fileName)'."
    }
    Assert-FfmpegVendorCondition ($Metadata.Exports.Count -eq $Library.pe.exportCount) "PE export count changed for '$($Library.fileName)'."
    Assert-FfmpegVendorExactStringSequence -Actual @($Metadata.Imports) -Expected @($Library.imports) -Context "PE imports for '$($Library.fileName)'"

    $actualDependencies = @($Metadata.Imports | Where-Object { $VendoredNames -ccontains $_ })
    Assert-FfmpegVendorExactStringSequence -Actual $actualDependencies -Expected @($Library.vendoredDependencies) -Context "vendored dependency graph for '$($Library.fileName)'"
    foreach ($import in $Metadata.Imports)
    {
        Assert-FfmpegVendorCondition (Test-FfmpegVendorImportIsAllowed -Import $import -VendoredNames $VendoredNames) "'$($Library.fileName)' imports unapproved dependency '$import'."
    }
    foreach ($requiredExport in $Library.requiredExports)
    {
        Assert-FfmpegVendorCondition ($Metadata.Exports -ccontains $requiredExport) "'$($Library.fileName)' is missing required export '$requiredExport'."
    }
    foreach ($forbiddenExport in $Library.forbiddenExports)
    {
        Assert-FfmpegVendorCondition (-not ($Metadata.Exports -ccontains $forbiddenExport)) "'$($Library.fileName)' exposes forbidden export '$forbiddenExport'."
    }
}

function Assert-FfmpegVendorAsciiText
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Text,
        [Parameter(Mandatory = $true)]
        [string[]] $Tokens,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    foreach ($token in $Tokens)
    {
        Assert-FfmpegVendorCondition ($Text.Contains($token, [StringComparison]::Ordinal)) "$Context is missing marker '$token'."
    }
}

function Get-FfmpegVendorEmbeddedConfiguration
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $text = [Text.Encoding]::ASCII.GetString($Bytes)
    $matches = @()
    $searchStart = 0
    while ($searchStart -lt $text.Length)
    {
        $start = $text.IndexOf('--prefix=', $searchStart, [StringComparison]::Ordinal)
        if ($start -lt 0)
        {
            break
        }
        $end = $text.IndexOf([char] 0, $start)
        if ($end -lt 0)
        {
            $end = $text.Length
        }
        $candidate = $text.Substring($start, $end - $start)
        if ($candidate.Contains('--enable-version3', [StringComparison]::Ordinal))
        {
            $matches += $candidate
        }
        $searchStart = $start + 1
    }
    Assert-FfmpegVendorCondition ($matches.Count -eq 1) "$Context does not contain exactly one FFmpeg configuration string."
    [byte[]] $configurationBytes = [Text.Encoding]::ASCII.GetBytes($matches[0])
    return [pscustomobject] @{
        Text = $matches[0]
        Sha256 = Get-FfmpegVendorSha256 -Bytes $configurationBytes
    }
}

function Assert-FfmpegVendorConfiguration
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $ConfigurationLock,
        [Parameter(Mandatory = $true)]
        [object] $Configuration,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition ($Configuration.Text -ceq $ConfigurationLock.text) "$Context does not match the locked exact text."
    Assert-FfmpegVendorCondition ($Configuration.Sha256 -ceq $ConfigurationLock.sha256) "$Context SHA-256 does not match the lock."
    Assert-FfmpegVendorAsciiText -Text $Configuration.Text -Tokens @($ConfigurationLock.requiredTokens) -Context $Context
    foreach ($token in $ConfigurationLock.forbiddenTokens)
    {
        Assert-FfmpegVendorCondition (-not $Configuration.Text.Contains($token, [StringComparison]::Ordinal)) "$Context contains forbidden token '$token'."
    }
}

function Assert-FfmpegVendorByteIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [object] $Library
    )

    $asciiText = [Text.Encoding]::ASCII.GetString($Bytes)
    $unicodeText = [Text.Encoding]::Unicode.GetString($Bytes)
    foreach ($token in @($Lock.identity.buildIdentity, 'FFmpeg Project', 'Copyright (C) 2000-2025', 'license: LGPL version 3 or later'))
    {
        Assert-FfmpegVendorCondition (
            $asciiText.Contains($token, [StringComparison]::Ordinal) -or
            $unicodeText.Contains($token, [StringComparison]::Ordinal)
        ) "embedded identity in '$($Library.fileName)' is missing marker '$token'."
    }
}

function Assert-FfmpegVendorLibrariesFromBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [Collections.IDictionary] $LibraryBytes,
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorExactStringSet -Actual @($LibraryBytes.Keys) -Expected @($Lock.libraries | ForEach-Object fileName) -Context 'library byte map'
    [string[]] $vendoredNames = @($Lock.libraries | ForEach-Object fileName)
    foreach ($library in $Lock.libraries)
    {
        $bytes = [byte[]] $LibraryBytes[$library.fileName]
        $admitted = @($Lock.archive.admittedFiles | Where-Object { $_.kind -ceq 'shared-library' -and $_.archivePath.EndsWith('/' + $library.fileName, [StringComparison]::Ordinal) })
        Assert-FfmpegVendorCondition ($admitted.Count -eq 1) "No unique admitted archive record exists for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($bytes.LongLength -eq $admitted[0].length) "Library '$($library.fileName)' has an unexpected staged length."
        Assert-FfmpegVendorCondition ((Get-FfmpegVendorSha256 -Bytes $bytes) -ceq $admitted[0].sha256) "Library '$($library.fileName)' has an unexpected staged SHA-256."
        $metadata = Read-FfmpegVendorPeMetadata -Bytes $bytes -Context "library '$($library.fileName)'"
        Assert-FfmpegVendorPeMatches -Library $library -Metadata $metadata -VendoredNames $vendoredNames
        Assert-FfmpegVendorByteIdentity -Bytes $bytes -Lock $Lock -Library $library
    }

    $configurationLibrary = @($Lock.libraries | Where-Object { $_.fileName -ceq $Lock.capabilities.configuration.library })
    Assert-FfmpegVendorCondition ($configurationLibrary.Count -eq 1) 'Configuration library is not uniquely defined.'
    $configuration = Get-FfmpegVendorEmbeddedConfiguration -Bytes ([byte[]] $LibraryBytes[$Lock.capabilities.configuration.library]) -Context 'embedded FFmpeg configuration'
    Assert-FfmpegVendorConfiguration -ConfigurationLock $Lock.capabilities.configuration -Configuration $configuration -Context 'embedded FFmpeg configuration'
    Assert-FfmpegVendorCondition ($Lock.identity.configurationSha256 -ceq $configuration.Sha256) 'Identity configuration SHA-256 disagrees with embedded configuration.'

    foreach ($marker in $Lock.capabilities.requiredMarkers)
    {
        Assert-FfmpegVendorCondition ($LibraryBytes.Contains($marker.library)) "Capability marker library '$($marker.library)' is not admitted."
        $text = [Text.Encoding]::ASCII.GetString([byte[]] $LibraryBytes[$marker.library])
        Assert-FfmpegVendorAsciiText -Text $text -Tokens @($marker.tokens) -Context "capability markers in '$($marker.library)'"
    }
}

function Assert-FfmpegVendorLibraryProfile
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    $expectedLibraries = @(
        @('avformat-61.dll', 61, 61, 7, 100, 3999588, 190, @('avcodec-61.dll', 'avutil-59.dll')),
        @('avcodec-61.dll', 61, 61, 19, 101, 4002661, 273, @('avutil-59.dll', 'swresample-5.dll')),
        @('avutil-59.dll', 59, 59, 39, 100, 3876708, 599, @()),
        @('swscale-8.dll', 8, 8, 3, 100, 525156, 31, @('avutil-59.dll')),
        @('swresample-5.dll', 5, 5, 3, 100, 328548, 23, @('avutil-59.dll'))
    )
    Assert-FfmpegVendorCondition ($Lock.libraries.Count -eq $expectedLibraries.Count) 'Library admission count changed.'
    for ($index = 0; $index -lt $expectedLibraries.Count; $index++)
    {
        $expected = $expectedLibraries[$index]
        $library = $Lock.libraries[$index]
        Assert-FfmpegVendorCondition ($library.fileName -ceq $expected[0]) "Library order/name changed at index $index."
        Assert-FfmpegVendorCondition ($library.abiMajor -eq $expected[1]) "ABI major changed for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($library.apiVersion.major -eq $expected[2]) "API major changed for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($library.apiVersion.minor -eq $expected[3]) "API minor changed for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($library.apiVersion.micro -eq $expected[4]) "API micro changed for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($library.apiVersion.packed -eq $expected[5]) "Packed API version changed for '$($library.fileName)'."
        $calculatedPacked = ($library.apiVersion.major -shl 16) -bor ($library.apiVersion.minor -shl 8) -bor $library.apiVersion.micro
        Assert-FfmpegVendorCondition ($library.apiVersion.packed -eq $calculatedPacked) "Packed API version is inconsistent for '$($library.fileName)'."
        Assert-FfmpegVendorCondition ($library.pe.exportCount -eq $expected[6]) "Export count changed for '$($library.fileName)'."
        Assert-FfmpegVendorExactStringSequence -Actual @($library.vendoredDependencies) -Expected @($expected[7]) -Context "locked vendored graph for '$($library.fileName)'"
        foreach ($property in @('machine', 'optionalMagic', 'imageBase', 'subsystem', 'characteristics', 'dllCharacteristics', 'timestamp'))
        {
            $profileValue = switch ($property)
            {
                'machine' { 34404 }
                'optionalMagic' { 523 }
                'imageBase' { 6442450944 }
                'subsystem' { 3 }
                'characteristics' { 8750 }
                'dllCharacteristics' { 352 }
                'timestamp' { 1743424474 }
            }
            Assert-FfmpegVendorCondition ($library.pe.$property -eq $profileValue) "PE profile property '$property' changed for '$($library.fileName)'."
        }
    }

    $avUtilLibrary = @($Lock.libraries | Where-Object fileName -ceq 'avutil-59.dll')
    Assert-FfmpegVendorCondition ($avUtilLibrary.Count -eq 1 -and $avUtilLibrary[0].requiredExports -ccontains 'av_display_rotation_get') 'Required display-rotation export was removed from the avutil profile.'

    Assert-FfmpegVendorCondition ($Lock.capabilities.configuration.library -ceq 'avutil-59.dll') 'Configuration source library changed.'
    Assert-FfmpegVendorCondition ($Lock.capabilities.configuration.sha256 -ceq '59B7885BC436F304CF5DD14D0E67BEDCFECF6153E95566817E3659C9BBD22344') 'Configuration fingerprint changed.'
    Assert-FfmpegVendorCondition ($Lock.capabilities.configuration.sha256 -ceq $Lock.identity.configurationSha256) 'Configuration identity fingerprints disagree.'
    [byte[]] $configurationBytes = [Text.Encoding]::ASCII.GetBytes([string] $Lock.capabilities.configuration.text)
    Assert-FfmpegVendorCondition ((Get-FfmpegVendorSha256 -Bytes $configurationBytes) -ceq $Lock.capabilities.configuration.sha256) 'Locked exact configuration text SHA-256 changed.'
}

function Assert-FfmpegVendorAbiProfile
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorCondition ($Lock.abi.callingConvention -ceq 'cdecl') 'Calling convention changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.pointerSize -eq 8) 'Pointer size changed.'
    $expected = @(
        @('AVFormatContext', 472, 8, @(@('nb_streams', 44), @('streams', 48), @('url', 88), @('duration', 104), @('flags', 128), @('interrupt_callback', 216))),
        @('AVStream', 232, 8, @(@('index', 8), @('id', 12), @('codecpar', 16), @('time_base', 32), @('start_time', 40), @('duration', 48), @('sample_aspect_ratio', 72), @('avg_frame_rate', 88), @('side_data', 200), @('nb_side_data', 208))),
        @('AVCodecParameters', 176, 8, @(@('codec_type', 0), @('codec_id', 4), @('codec_tag', 8), @('extradata', 16), @('extradata_size', 24), @('coded_side_data', 32), @('nb_coded_side_data', 40), @('format', 44), @('bit_rate', 48), @('width', 72), @('height', 76), @('sample_aspect_ratio', 80), @('framerate', 88))),
        @('AVPacket', 104, 8, @(@('pts', 8), @('dts', 16), @('data', 24), @('size', 32), @('stream_index', 36), @('flags', 40), @('side_data', 48), @('side_data_elems', 56), @('duration', 64), @('time_base', 96))),
        @('AVPacketSideData', 24, 8, @(@('data', 0), @('size', 8), @('type', 16))),
        @('AVFrame', 440, 8, @(@('data', 0), @('linesize', 64), @('extended_data', 96), @('width', 104), @('height', 108), @('format', 116), @('sample_aspect_ratio', 128), @('pts', 136), @('flags', 292), @('best_effort_timestamp', 320), @('duration', 432))),
        @('AVCodecContext', 864, 8, @(@('time_base', 84), @('sample_aspect_ratio', 132), @('thread_count', 656))),
        @('AVRational', 8, 4, @(@('num', 0), @('den', 4))),
        @('AVIOInterruptCB', 16, 8, @(@('callback', 0), @('opaque', 8)))
    )
    Assert-FfmpegVendorCondition ($Lock.abi.types.Count -eq $expected.Count) 'ABI type count changed.'
    for ($typeIndex = 0; $typeIndex -lt $expected.Count; $typeIndex++)
    {
        $expectedType = $expected[$typeIndex]
        $actualType = $Lock.abi.types[$typeIndex]
        Assert-FfmpegVendorCondition ($actualType.name -ceq $expectedType[0]) "ABI type order/name changed at index $typeIndex."
        Assert-FfmpegVendorCondition ($actualType.size -eq $expectedType[1]) "ABI size changed for '$($actualType.name)'."
        Assert-FfmpegVendorCondition ($actualType.alignment -eq $expectedType[2]) "ABI alignment changed for '$($actualType.name)'."
        Assert-FfmpegVendorCondition ($actualType.fields.Count -eq $expectedType[3].Count) "ABI field count changed for '$($actualType.name)'."
        for ($fieldIndex = 0; $fieldIndex -lt $expectedType[3].Count; $fieldIndex++)
        {
            Assert-FfmpegVendorCondition ($actualType.fields[$fieldIndex].name -ceq $expectedType[3][$fieldIndex][0]) "ABI field order/name changed for '$($actualType.name)'."
            Assert-FfmpegVendorCondition ($actualType.fields[$fieldIndex].offset -eq $expectedType[3][$fieldIndex][1]) "ABI offset changed for '$($actualType.name).$($actualType.fields[$fieldIndex].name)'."
            Assert-FfmpegVendorCondition ($actualType.fields[$fieldIndex].offset -lt $actualType.size) "ABI offset is outside '$($actualType.name)'."
        }
    }

    Assert-FfmpegVendorCondition ($Lock.abi.enums.Count -eq 1) 'ABI enum count changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.enums[0].name -ceq 'AVPacketSideDataType') 'ABI packet-side-data enum changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.enums[0].underlyingType -ceq 'int') 'ABI packet-side-data enum underlying type changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.enums[0].members.Count -eq 1) 'ABI packet-side-data enum member count changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.enums[0].members[0].name -ceq 'AV_PKT_DATA_DISPLAYMATRIX') 'ABI display-matrix enum member changed.'
    Assert-FfmpegVendorCondition ($Lock.abi.enums[0].members[0].value -eq 5) 'ABI display-matrix enum value changed.'

    $expectedConstants = @(
        @('AV_PKT_FLAG_KEY', 'int', 1),
        @('AV_PKT_FLAG_CORRUPT', 'int', 2),
        @('AV_FRAME_FLAG_CORRUPT', 'int', 1),
        @('AV_FRAME_FLAG_KEY', 'int', 2),
        @('AV_FRAME_FLAG_DISCARD', 'int', 4),
        @('AV_FRAME_FLAG_INTERLACED', 'int', 8),
        @('AV_FRAME_FLAG_TOP_FIELD_FIRST', 'int', 16)
    )
    Assert-FfmpegVendorCondition ($Lock.abi.constants.Count -eq $expectedConstants.Count) 'ABI constant count changed.'
    for ($constantIndex = 0; $constantIndex -lt $expectedConstants.Count; $constantIndex++)
    {
        $expectedConstant = $expectedConstants[$constantIndex]
        $actualConstant = $Lock.abi.constants[$constantIndex]
        Assert-FfmpegVendorCondition ($actualConstant.name -ceq $expectedConstant[0]) "ABI constant name changed at index $constantIndex."
        Assert-FfmpegVendorCondition ($actualConstant.type -ceq $expectedConstant[1]) "ABI constant type changed for '$($actualConstant.name)'."
        Assert-FfmpegVendorCondition ($actualConstant.value -eq $expectedConstant[2]) "ABI constant value changed for '$($actualConstant.name)'."
    }
}

function ConvertTo-FfmpegVendorPascalCase
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Value
    )

    $known = @{
        'AVFormatContext' = 'AvFormatContext'
        'AVStream' = 'AvStream'
        'AVCodecParameters' = 'AvCodecParameters'
        'AVPacket' = 'AvPacket'
        'AVPacketSideData' = 'AvPacketSideData'
        'AVFrame' = 'AvFrame'
        'AVCodecContext' = 'AvCodecContext'
        'AVRational' = 'AvRational'
        'AVIOInterruptCB' = 'AvioInterruptCallback'
        'AVPacketSideDataType' = 'AvPacketSideDataType'
        'avg_frame_rate' = 'AvgFrameRate'
        'sample_aspect_ratio' = 'SampleAspectRatio'
        'best_effort_timestamp' = 'BestEffortTimestamp'
        'interrupt_callback' = 'InterruptCallback'
        'thread_count' = 'ThreadCount'
        'stream_index' = 'StreamIndex'
        'time_base' = 'TimeBase'
        'start_time' = 'StartTime'
        'AV_PKT_DATA_DISPLAYMATRIX' = 'AvPacketDataDisplayMatrix'
        'AV_PKT_FLAG_KEY' = 'AvPacketFlagKey'
        'AV_PKT_FLAG_CORRUPT' = 'AvPacketFlagCorrupt'
        'AV_FRAME_FLAG_CORRUPT' = 'AvFrameFlagCorrupt'
        'AV_FRAME_FLAG_KEY' = 'AvFrameFlagKey'
        'AV_FRAME_FLAG_DISCARD' = 'AvFrameFlagDiscard'
        'AV_FRAME_FLAG_INTERLACED' = 'AvFrameFlagInterlaced'
        'AV_FRAME_FLAG_TOP_FIELD_FIRST' = 'AvFrameFlagTopFieldFirst'
    }
    if ($known.Contains($Value))
    {
        return [string] $known[$Value]
    }
    if (-not $Value.Contains('_'))
    {
        return $Value.Substring(0, 1).ToUpperInvariant() + $Value.Substring(1)
    }
    $parts = $Value.Split('_', [StringSplitOptions]::RemoveEmptyEntries)
    $builder = [Text.StringBuilder]::new()
    foreach ($part in $parts)
    {
        [void] $builder.Append($part.Substring(0, 1).ToUpperInvariant())
        [void] $builder.Append($part.Substring(1))
    }
    return $builder.ToString()
}

function New-FfmpegAbiConstantsText
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    $lines = [Collections.Generic.List[string]]::new()
    $lines.Add('namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;')
    $lines.Add('')
    $lines.Add('internal static class FfmpegAbiConstants')
    $lines.Add('{')
    $lines.Add("    internal const int PointerSize = $($Lock.abi.pointerSize);")
    $lines.Add("    internal const string CallingConvention = `"Cdecl`";")
    $lines.Add("    internal const string FfmpegVersion = `"$($Lock.identity.ffmpegVersion)`";")
    $lines.Add("    internal const string BuildIdentity = `"$($Lock.identity.buildIdentity)`";")
    $lines.Add("    internal const string SourceRevision = `"$($Lock.identity.sourceRevision)`";")
    $lines.Add('')
    $libraryNames = @{
        'avformat-61.dll' = 'AvFormat'
        'avcodec-61.dll' = 'AvCodec'
        'avutil-59.dll' = 'AvUtil'
        'swscale-8.dll' = 'SwScale'
        'swresample-5.dll' = 'SwResample'
    }
    foreach ($library in $Lock.libraries)
    {
        $name = [string] $libraryNames[$library.fileName]
        $lines.Add("    internal const int $($name)AbiMajor = $($library.abiMajor);")
        $lines.Add("    internal const int $($name)ApiVersion = $($library.apiVersion.packed);")
    }
    $lines.Add('')
    foreach ($type in $Lock.abi.types)
    {
        $typeName = ConvertTo-FfmpegVendorPascalCase -Value $type.name
        $lines.Add("    internal const int $($typeName)Size = $($type.size);")
        $lines.Add("    internal const int $($typeName)Alignment = $($type.alignment);")
        foreach ($field in $type.fields)
        {
            $fieldName = ConvertTo-FfmpegVendorPascalCase -Value $field.name
            $lines.Add("    internal const int $($typeName)$($fieldName)Offset = $($field.offset);")
        }
        $lines.Add('')
    }
    foreach ($enum in $Lock.abi.enums)
    {
        $enumName = ConvertTo-FfmpegVendorPascalCase -Value $enum.name
        $lines.Add("    internal enum $enumName : $($enum.underlyingType)")
        $lines.Add('    {')
        foreach ($member in $enum.members)
        {
            $memberName = ConvertTo-FfmpegVendorPascalCase -Value $member.name
            $lines.Add("        $memberName = $($member.value),")
        }
        $lines.Add('    }')
        $lines.Add('')
    }
    foreach ($constant in $Lock.abi.constants)
    {
        $constantName = ConvertTo-FfmpegVendorPascalCase -Value $constant.name
        $lines.Add("    internal const $($constant.type) $constantName = $($constant.value);")
    }
    $lines.Add('')
    if ($lines[$lines.Count - 1] -eq '')
    {
        $lines.RemoveAt($lines.Count - 1)
    }
    $lines.Add('}')
    return ($lines -join "`n") + "`n"
}

function New-FfmpegVendorManifestText
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    $files = @()
    $admittedLibraries = @($Lock.archive.admittedFiles | Where-Object kind -ceq 'shared-library')
    foreach ($file in $admittedLibraries)
    {
        $files += [ordered] @{
            path = [IO.Path]::GetFileName($file.destination)
            length = [long] $file.length
            sha256 = [string] $file.sha256
        }
    }
    $libraries = @()
    foreach ($library in $Lock.libraries)
    {
        $libraries += [ordered] @{
            fileName = [string] $library.fileName
            abiMajor = [int] $library.abiMajor
            packedVersion = [int] $library.apiVersion.packed
            vendoredDependencies = @($library.vendoredDependencies | ForEach-Object { [string] $_ })
        }
    }
    $manifest = [ordered] @{
        schemaVersion = [int] $Lock.schemaVersion
        profile = [string] $Lock.profile
        packageId = [string] $Lock.legal.offer.packageId
        architecture = [string] $Lock.identity.architecture
        ffmpegVersion = [string] $Lock.identity.ffmpegVersion
        buildIdentity = [string] $Lock.identity.buildIdentity
        sourceRevision = [string] $Lock.identity.sourceRevision
        sourceRevisionShort = [string] $Lock.identity.sourceRevisionShort
        spdxLicense = [string] $Lock.identity.spdxLicense
        archiveSha256 = [string] $Lock.archive.sha256
        archiveReleaseUrl = [string] $Lock.archive.origin.releaseUrl
        archiveDownloadUrl = [string] $Lock.archive.origin.downloadUrl
        archiveEntryAllowlistSha256 = [string] $Lock.archive.entryAllowlist.sha256
        archiveEntryCount = [int] $Lock.archive.entryAllowlist.entryCount
        sourceRepository = [string] $Lock.legal.source.repository
        sourceCommitUrl = [string] $Lock.legal.source.commitUrl
        sourceSnapshotUrl = [string] $Lock.legal.source.snapshotUrl
        configurationSha256 = [string] $Lock.identity.configurationSha256
        configuration = [string] $Lock.capabilities.configuration.text
        sourceOfferRequestUrl = [string] $Lock.legal.offer.requestUrl
        files = $files
        libraries = $libraries
        legalPaths = @($Lock.legal.paths | ForEach-Object { [string] $_ })
    }
    $json = ConvertTo-Json -InputObject $manifest -Depth 20
    $json = $json -replace "`r`n", "`n" -replace "`r", "`n"
    return $json + "`n"
}

function Write-FfmpegVendorUtf8File
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Text,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot
    )

    Assert-FfmpegVendorCondition (-not $Text.Contains("`r")) "Generated text for '$Path' cannot contain carriage returns."
    [byte[]] $bytes = [Text.UTF8Encoding]::new($false).GetBytes($Text)
    Write-FfmpegVendorBytes -Path $Path -Bytes $bytes -BoundaryRoot $BoundaryRoot
}

function Write-FfmpegVendorBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    $directory = [IO.Path]::GetDirectoryName($fullPath)
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor file write'
    [void] (New-FfmpegVendorSafeDirectory -Path $directory -BoundaryRoot $BoundaryRoot)
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor file write'
    [IO.File]::WriteAllBytes($fullPath, $Bytes)
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor file write'
}

function Copy-FfmpegVendorFile
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $SourcePath,
        [Parameter(Mandatory = $true)]
        [string] $DestinationPath,
        [Parameter(Mandatory = $true)]
        [string] $SourceBoundaryRoot,
        [Parameter(Mandatory = $true)]
        [string] $DestinationBoundaryRoot,
        [switch] $Overwrite
    )

    $source = [IO.Path]::GetFullPath($SourcePath)
    $destination = [IO.Path]::GetFullPath($DestinationPath)
    Assert-FfmpegVendorCondition ([IO.File]::Exists($source)) "Source file '$source' is missing."
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor file copy source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor file copy destination'
    [void] (New-FfmpegVendorSafeDirectory -Path ([IO.Path]::GetDirectoryName($destination)) -BoundaryRoot $DestinationBoundaryRoot)
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor file copy source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor file copy destination'
    [IO.File]::Copy($source, $destination, [bool] $Overwrite)
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor file copy source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor file copy destination'
}

function Assert-FfmpegVendorSameVolume
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $FirstPath,
        [Parameter(Mandatory = $true)]
        [string] $SecondPath
    )

    $firstRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($FirstPath))
    $secondRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($SecondPath))
    Assert-FfmpegVendorCondition (-not [string]::IsNullOrEmpty($firstRoot) -and -not [string]::IsNullOrEmpty($secondRoot) -and $firstRoot -ieq $secondRoot) "Vendor transaction paths must be on the same volume: '$FirstPath' ($firstRoot), '$SecondPath' ($secondRoot)."
}

function Move-FfmpegVendorPath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $SourcePath,
        [Parameter(Mandatory = $true)]
        [string] $DestinationPath,
        [Parameter(Mandatory = $true)]
        [string] $SourceBoundaryRoot,
        [Parameter(Mandatory = $true)]
        [string] $DestinationBoundaryRoot
    )

    $source = [IO.Path]::GetFullPath($SourcePath)
    $destination = [IO.Path]::GetFullPath($DestinationPath)
    $sourceItem = Get-Item -LiteralPath $source -Force -ErrorAction SilentlyContinue
    Assert-FfmpegVendorCondition ($null -ne $sourceItem) "Vendor move source '$source' is missing."
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor move source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor move destination'
    Assert-FfmpegVendorCondition ($null -eq (Get-Item -LiteralPath $destination -Force -ErrorAction SilentlyContinue)) "Vendor move destination '$destination' already exists."
    [void] (New-FfmpegVendorSafeDirectory -Path ([IO.Path]::GetDirectoryName($destination)) -BoundaryRoot $DestinationBoundaryRoot)
    Assert-FfmpegVendorSameVolume -FirstPath $source -SecondPath $destination
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor move source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor move destination'
    if ($sourceItem.PSIsContainer)
    {
        [IO.Directory]::Move($source, $destination)
    }
    else
    {
        [IO.File]::Move($source, $destination)
    }
    Assert-FfmpegVendorCondition (-not [IO.File]::Exists($source) -and -not [IO.Directory]::Exists($source)) "Vendor move source '$source' still exists after the move."
    Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $SourceBoundaryRoot -Context 'Vendor move source'
    Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $DestinationBoundaryRoot -Context 'Vendor move destination'
}

function Remove-FfmpegVendorSafePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor path removal'
    $item = Get-Item -LiteralPath $fullPath -Force -ErrorAction SilentlyContinue
    if ($null -eq $item)
    {
        Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor path removal'
        return
    }

    if ($item.PSIsContainer)
    {
        foreach ($entry in Get-ChildItem -LiteralPath $fullPath -Force)
        {
            Remove-FfmpegVendorSafePath -Path $entry.FullName -BoundaryRoot $BoundaryRoot
        }
        Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor directory removal'
        [IO.Directory]::Delete($fullPath, $false)
    }
    else
    {
        Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor file removal'
        [IO.File]::Delete($fullPath)
    }
    Assert-FfmpegVendorMutationPath -Path $fullPath -BoundaryRoot $BoundaryRoot -Context 'Vendor path removal'
}

function Get-FfmpegVendorFailureException
{
    param(
        [AllowNull()]
        [object] $Failure
    )

    if ($null -eq $Failure)
    {
        return $null
    }

    if ($Failure -is [System.Management.Automation.ErrorRecord])
    {
        return $Failure.Exception
    }
    if ($Failure -is [Exception])
    {
        return $Failure
    }
    return [InvalidOperationException]::new([string] $Failure)
}

function Test-FfmpegVendorIncompleteRollback
{
    param(
        [AllowNull()]
        [object] $Failure
    )

    [Exception] $exception = Get-FfmpegVendorFailureException -Failure $Failure
    if ($null -eq $exception)
    {
        return $false
    }

    while ($null -ne $exception)
    {
        if ([bool] $exception.Data['FfmpegVendorRollbackIncomplete'])
        {
            return $true
        }
        $exception = $exception.InnerException
    }
    return $false
}

function Complete-FfmpegVendorTransactionCleanup
{
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]
        [string] $TransactionRoot,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot,
        [AllowNull()]
        [object] $Failure = $null
    )

    $transactionPath = [IO.Path]::GetFullPath($TransactionRoot)
    Assert-FfmpegVendorMutationPath -Path $transactionPath -BoundaryRoot $BoundaryRoot -Context 'Vendor transaction cleanup'
    if (Test-FfmpegVendorIncompleteRollback -Failure $Failure)
    {
        Write-Warning "FFmpeg vendor rollback was incomplete; recovery evidence retained at '$transactionPath'."
        return
    }

    Remove-FfmpegVendorSafePath -Path $transactionPath -BoundaryRoot $BoundaryRoot
}

function Complete-FfmpegVendorFailedTransactionCleanup
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $TransactionRoot,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot,
        [Parameter(Mandatory = $true)]
        [object] $Failure
    )

    try
    {
        Complete-FfmpegVendorTransactionCleanup -TransactionRoot $TransactionRoot -BoundaryRoot $BoundaryRoot -Failure $Failure
    }
    catch
    {
        [Exception] $primaryFailure = Get-FfmpegVendorFailureException -Failure $Failure
        $cleanupFailure = $_
        $recoveryRoot = [IO.Path]::GetFullPath($TransactionRoot)
        $cleanupException = [InvalidOperationException]::new(
            "FFmpeg vendor transaction failed: $($primaryFailure.Message) Cleanup also failed: $($cleanupFailure.Exception.Message) Recovery root retained at '$recoveryRoot'.",
            $primaryFailure)
        $cleanupException.Data['FfmpegVendorCleanupFailed'] = $true
        $cleanupException.Data['FfmpegVendorRecoveryRoot'] = $recoveryRoot
        throw $cleanupException
    }
}

function Invoke-FfmpegVendorAtomicReplace
{
    param(
        [Parameter(Mandatory = $true)]
        [object[]] $Replacements,
        [Parameter(Mandatory = $true)]
        [string] $TransactionRoot,
        [Parameter(Mandatory = $true)]
        [string] $DestinationRoot,
        [Parameter(Mandatory = $true)]
        [scriptblock] $PostInstall
    )

    Assert-FfmpegVendorCondition ($Replacements.Count -gt 0) 'Vendor transaction requires at least one replacement.'
    $destinationBoundary = [IO.Path]::GetFullPath($DestinationRoot)
    Assert-FfmpegVendorNoReparsePath -Path $destinationBoundary
    $transactionPath = New-FfmpegVendorSafeDirectory -Path $TransactionRoot -BoundaryRoot $destinationBoundary
    $backupRoot = New-FfmpegVendorSafeDirectory -Path (Join-Path $transactionPath 'backups') -BoundaryRoot $transactionPath
    $states = @()
    for ($index = 0; $index -lt $Replacements.Count; $index++)
    {
        $replacement = $Replacements[$index]
        $source = [IO.Path]::GetFullPath([string] $replacement.SourcePath)
        $destination = [IO.Path]::GetFullPath([string] $replacement.DestinationPath)
        $backup = Join-Path $backupRoot $index.ToString('D3')
        $sourceItem = Get-Item -LiteralPath $source -Force -ErrorAction SilentlyContinue
        Assert-FfmpegVendorCondition ($null -ne $sourceItem) "Vendor transaction source '$source' is missing."
        Assert-FfmpegVendorMutationPath -Path $source -BoundaryRoot $transactionPath -Context 'Vendor transaction source'
        Assert-FfmpegVendorMutationPath -Path $destination -BoundaryRoot $destinationBoundary -Context 'Vendor transaction destination'
        Assert-FfmpegVendorMutationPath -Path $backup -BoundaryRoot $transactionPath -Context 'Vendor transaction backup'
        Assert-FfmpegVendorSameVolume -FirstPath $source -SecondPath $destination
        Assert-FfmpegVendorSameVolume -FirstPath $destination -SecondPath $backup
        $destinationItem = Get-Item -LiteralPath $destination -Force -ErrorAction SilentlyContinue
        $hadOriginal = $null -ne $destinationItem
        if ($hadOriginal)
        {
            Assert-FfmpegVendorNoReparsePath -Path $destination
            Assert-FfmpegVendorCondition ($sourceItem.PSIsContainer -eq $destinationItem.PSIsContainer) "Vendor transaction source and destination types differ for '$destination'."
        }
        $states += [pscustomobject] @{
            SourcePath = $source
            DestinationPath = $destination
            BackupPath = $backup
            HadOriginal = $hadOriginal
            BackupAttempted = $false
            BackedUp = $false
            InstallAttempted = $false
            Installed = $false
        }
    }

    try
    {
        foreach ($state in $states)
        {
            if ($state.HadOriginal)
            {
                $state.BackupAttempted = $true
                Move-FfmpegVendorPath -SourcePath $state.DestinationPath -DestinationPath $state.BackupPath -SourceBoundaryRoot $destinationBoundary -DestinationBoundaryRoot $transactionPath
                $state.BackedUp = $true
            }
        }
        foreach ($state in $states)
        {
            $state.InstallAttempted = $true
            Move-FfmpegVendorPath -SourcePath $state.SourcePath -DestinationPath $state.DestinationPath -SourceBoundaryRoot $transactionPath -DestinationBoundaryRoot $destinationBoundary
            $state.Installed = $true
        }
        & $PostInstall
    }
    catch
    {
        $transactionFailure = $_
        $rollbackErrors = @()
        for ($index = $states.Count - 1; $index -ge 0; $index--)
        {
            $state = $states[$index]
            try
            {
                $destinationExists = $null -ne (Get-Item -LiteralPath $state.DestinationPath -Force -ErrorAction SilentlyContinue)
                $sourceExists = $null -ne (Get-Item -LiteralPath $state.SourcePath -Force -ErrorAction SilentlyContinue)
                if (($state.Installed -or ($state.InstallAttempted -and -not $sourceExists)) -and $destinationExists)
                {
                    Remove-FfmpegVendorSafePath -Path $state.DestinationPath -BoundaryRoot $destinationBoundary
                    $state.Installed = $false
                }
                $backupExists = $null -ne (Get-Item -LiteralPath $state.BackupPath -Force -ErrorAction SilentlyContinue)
                if (($state.BackedUp -or ($state.BackupAttempted -and $backupExists)) -and $backupExists)
                {
                    Assert-FfmpegVendorCondition ($null -eq (Get-Item -LiteralPath $state.DestinationPath -Force -ErrorAction SilentlyContinue)) "Vendor rollback destination '$($state.DestinationPath)' is not empty."
                    Move-FfmpegVendorPath -SourcePath $state.BackupPath -DestinationPath $state.DestinationPath -SourceBoundaryRoot $transactionPath -DestinationBoundaryRoot $destinationBoundary
                    $state.BackedUp = $false
                }
            }
            catch
            {
                $rollbackErrors += $_.Exception.Message
            }
        }
        foreach ($state in $states)
        {
            try
            {
                $destinationExists = $null -ne (Get-Item -LiteralPath $state.DestinationPath -Force -ErrorAction SilentlyContinue)
                $backupExists = $null -ne (Get-Item -LiteralPath $state.BackupPath -Force -ErrorAction SilentlyContinue)
                Assert-FfmpegVendorMutationPath -Path $state.DestinationPath -BoundaryRoot $destinationBoundary -Context 'Vendor rollback destination state'
                Assert-FfmpegVendorMutationPath -Path $state.BackupPath -BoundaryRoot $transactionPath -Context 'Vendor rollback backup state'
                Assert-FfmpegVendorCondition ($destinationExists -eq $state.HadOriginal) "Vendor rollback did not restore the expected destination state for '$($state.DestinationPath)'."
                Assert-FfmpegVendorCondition (-not $backupExists) "Vendor rollback did not consume backup '$($state.BackupPath)'."
            }
            catch
            {
                $rollbackErrors += $_.Exception.Message
            }
        }
        if ($rollbackErrors.Count -gt 0)
        {
            $rollbackException = [InvalidOperationException]::new(
                "FFmpeg vendor transaction failed and rollback was incomplete: $($transactionFailure.Exception.Message) Rollback errors: $($rollbackErrors -join ' | ') Recovery root retained at '$transactionPath'.",
                $transactionFailure.Exception)
            $rollbackException.Data['FfmpegVendorRollbackIncomplete'] = $true
            $rollbackException.Data['FfmpegVendorRecoveryRoot'] = $transactionPath
            throw $rollbackException
        }
        throw
    }
}

function Install-FfmpegVendorStagedPayload
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot,
        [Parameter(Mandatory = $true)]
        [string] $StagingRepositoryRoot,
        [Parameter(Mandatory = $true)]
        [string] $TransactionRoot
    )

    $liveProjectRoot = Join-Path $RepositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $stagingProjectRoot = Join-Path $StagingRepositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    Assert-FfmpegVendorPayload -Lock $Lock -RepositoryRoot $StagingRepositoryRoot
    $replacements = @(
        [pscustomobject] @{
            SourcePath = Join-Path $stagingProjectRoot 'runtimes/win-x64/native'
            DestinationPath = Join-Path $liveProjectRoot 'runtimes/win-x64/native'
        },
        [pscustomobject] @{
            SourcePath = Join-Path $stagingProjectRoot 'notices'
            DestinationPath = Join-Path $liveProjectRoot 'notices'
        },
        [pscustomobject] @{
            SourcePath = Join-Path $stagingProjectRoot ($Lock.generated.abiConstants.path -replace '^src/Maomi\.LLM\.Runtime\.Vision\.Video\.FFmpeg/', '' -replace '/', [IO.Path]::DirectorySeparatorChar)
            DestinationPath = Join-Path $RepositoryRoot ($Lock.generated.abiConstants.path -replace '/', [IO.Path]::DirectorySeparatorChar)
        }
    )
    Invoke-FfmpegVendorAtomicReplace -Replacements $replacements -TransactionRoot $TransactionRoot -DestinationRoot $RepositoryRoot -PostInstall {
        Assert-FfmpegVendorPayload -Lock $Lock -RepositoryRoot $RepositoryRoot
    }
}

function Assert-FfmpegVendorUtf8GeneratedBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $ActualBytes,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedText,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedHash,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition (-not ($ActualBytes.Length -ge 3 -and $ActualBytes[0] -eq 0xEF -and $ActualBytes[1] -eq 0xBB -and $ActualBytes[2] -eq 0xBF)) "$Context cannot have a UTF-8 BOM."
    [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $ActualBytes -Context $Context
    $utf8 = [Text.UTF8Encoding]::new($false, $true)
    $actualText = $utf8.GetString($canonical)
    Assert-FfmpegVendorCondition ($actualText.EndsWith("`n")) "$Context must end with LF."
    Assert-FfmpegVendorCondition ($actualText -ceq $ExpectedText) "$Context does not match deterministic generated text."
    $hash = Get-FfmpegVendorSha256 -Bytes $canonical
    Assert-FfmpegVendorCondition ($hash -ceq $ExpectedHash) "$Context SHA-256 does not match the lock."
}

function Assert-FfmpegVendorManifestBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $ActualBytes,
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorCondition (-not ($ActualBytes.Length -ge 3 -and $ActualBytes[0] -eq 0xEF -and $ActualBytes[1] -eq 0xBB -and $ActualBytes[2] -eq 0xBF)) 'FFMPEG-VENDOR-MANIFEST.json cannot have a UTF-8 BOM.'
    [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $ActualBytes -Context 'FFMPEG-VENDOR-MANIFEST.json'
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($canonical)
    Assert-FfmpegVendorIdentityText -Text $text -Context 'FFMPEG-VENDOR-MANIFEST.json'
    $expectedText = New-FfmpegVendorManifestText -Lock $Lock
    Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $canonical -ExpectedText $expectedText -ExpectedHash $Lock.generated.manifest.sha256 -Context 'FFMPEG-VENDOR-MANIFEST.json'
}

function Assert-FfmpegVendorPayload
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot
    )

    Assert-FfmpegVendorLibraryProfile -Lock $Lock
    Assert-FfmpegVendorAbiProfile -Lock $Lock
    $projectRoot = Join-Path $RepositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $payloadRoot = Join-Path $projectRoot 'runtimes/win-x64/native'
    $noticesRoot = Join-Path $projectRoot 'notices'
    [string[]] $entryAllowlist = Read-FfmpegVendorArchiveEntryAllowlist -Lock $Lock -RepositoryRoot $RepositoryRoot
    Assert-FfmpegVendorCondition ($entryAllowlist.Count -eq $Lock.archive.entryAllowlist.entryCount) 'Archive entry allowlist count changed after parsing.'
    Assert-FfmpegVendorCondition ([IO.Directory]::Exists($payloadRoot)) 'Vendored runtime payload directory is missing.'
    Assert-FfmpegVendorCondition ([IO.Directory]::Exists($noticesRoot)) 'Vendored notices directory is missing.'

    [string[]] $payloadNames = @($Lock.libraries | ForEach-Object fileName) + 'FFMPEG-VENDOR-MANIFEST.json'
    Assert-FfmpegVendorExactDirectoryEntries -Path $payloadRoot -ExpectedNames $payloadNames -Context 'native payload directory'

    $libraryBytes = @{}
    foreach ($library in $Lock.libraries)
    {
        $path = Get-FfmpegVendorExactCasePath -Root $payloadRoot -RelativePath $library.fileName
        $admitted = @($Lock.archive.admittedFiles | Where-Object { $_.kind -ceq 'shared-library' -and $_.destination.EndsWith('/' + $library.fileName, [StringComparison]::Ordinal) })
        Assert-FfmpegVendorCondition ($admitted.Count -eq 1) "No unique admitted record exists for '$($library.fileName)'."
        Assert-FfmpegVendorFileHash -Path $path -Length $admitted[0].length -Sha256 $admitted[0].sha256 -Context "Payload '$($library.fileName)'"
        $libraryBytes[$library.fileName] = [IO.File]::ReadAllBytes($path)
    }
    Assert-FfmpegVendorLibrariesFromBytes -LibraryBytes $libraryBytes -Lock $Lock

    $manifestPath = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath $Lock.generated.manifest.path
    [byte[]] $manifestBytes = [IO.File]::ReadAllBytes($manifestPath)
    Assert-FfmpegVendorManifestBytes -ActualBytes $manifestBytes -Lock $Lock

    $abiPath = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath $Lock.generated.abiConstants.path
    [byte[]] $abiBytes = [IO.File]::ReadAllBytes($abiPath)
    $abiText = New-FfmpegAbiConstantsText -Lock $Lock
    Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $abiBytes -ExpectedText $abiText -ExpectedHash $Lock.generated.abiConstants.sha256 -Context 'FfmpegAbiConstants.g.cs'

    Assert-FfmpegVendorLegalPayload -Lock $Lock -ProjectRoot $projectRoot
}

function Assert-FfmpegVendorLegalFileBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [object] $FileLock,
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-FfmpegVendorCondition (-not ($Bytes.Length -ge 3 -and $Bytes[0] -eq 0xEF -and $Bytes[1] -eq 0xBB -and $Bytes[2] -eq 0xBF)) "$Context cannot have a UTF-8 BOM."
    [byte[]] $canonical = Assert-FfmpegVendorCanonicalTextHash -Bytes $Bytes -Length $FileLock.length -Sha256 $FileLock.sha256 -Context $Context
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($canonical)
    switch ($FileLock.path)
    {
        'notices/FFMPEG-COPYRIGHT.txt'
        {
            Assert-FfmpegVendorIdentityText -Text $text -Context $Context
            Assert-FfmpegVendorAsciiText -Text $text -Tokens @($Lock.identity.buildIdentity, $Lock.identity.sourceRevision, $Lock.identity.spdxLicense, $Lock.legal.copyright.owner, $Lock.legal.copyright.years) -Context $Context
        }
        'notices/FFMPEG-SOURCE-OFFER.md'
        {
            Assert-FfmpegVendorIdentityText -Text $text -Context $Context
            Assert-FfmpegVendorAsciiText -Text $text -Tokens @($Lock.identity.buildIdentity, $Lock.identity.sourceRevision, $Lock.archive.origin.downloadUrl, $Lock.legal.source.snapshotUrl, $Lock.capabilities.configuration.sha256, $Lock.legal.offer.requestUrl, 'Corresponding Source', 'three years', 'Replacement') -Context $Context
        }
        'notices/LGPL-3.0-or-later.txt'
        {
            Assert-FfmpegVendorAsciiText -Text $text -Tokens @('GNU LESSER GENERAL PUBLIC LICENSE', 'Version 3, 29 June 2007') -Context $Context
            Assert-FfmpegVendorCondition (-not $text.Contains('Version 2.1, February 1999', [StringComparison]::Ordinal)) "$Context still contains the LGPL 2.1 header."
        }
        'notices/GPL-3.0-or-later.txt'
        {
            Assert-FfmpegVendorAsciiText -Text $text -Tokens @('GNU GENERAL PUBLIC LICENSE', 'Version 3, 29 June 2007') -Context $Context
        }
        default
        {
            throw "FFmpeg vendor verification failed: unknown legal path '$($FileLock.path)'."
        }
    }
}

function Assert-FfmpegVendorLegalPayload
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $ProjectRoot
    )

    $noticesRoot = Join-Path $ProjectRoot 'notices'
    [string[]] $legalNames = @($Lock.legal.paths | ForEach-Object { [IO.Path]::GetFileName($_) }) +
        'FFMPEG-LINUX-SOURCE-OFFER.md'
    Assert-FfmpegVendorExactDirectoryEntries -Path $noticesRoot -ExpectedNames $legalNames -Context 'legal notices directory'
    Assert-FfmpegVendorExactStringSequence -Actual @($Lock.legal.files | ForEach-Object path) -Expected @($Lock.legal.paths) -Context 'legal file records'
    foreach ($file in $Lock.legal.files)
    {
        $path = Get-FfmpegVendorExactCasePath -Root $ProjectRoot -RelativePath $file.path
        [byte[]] $bytes = [IO.File]::ReadAllBytes($path)
        Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $file -Lock $Lock -Context "Legal file '$($file.path)'"
    }
    $licenseRecord = @($Lock.legal.files | Where-Object path -ceq 'notices/LGPL-3.0-or-later.txt')
    $admittedLicense = @($Lock.archive.admittedFiles | Where-Object kind -ceq 'license')
    Assert-FfmpegVendorCondition ($licenseRecord.Count -eq 1 -and $admittedLicense.Count -eq 1) 'License evidence records are not unique.'
    Assert-FfmpegVendorCondition ($licenseRecord[0].length -eq $admittedLicense[0].length -and $licenseRecord[0].sha256 -ceq $admittedLicense[0].sha256) 'Committed license must exactly match the LGPLv3 archive license.'
}

function Assert-FfmpegVendorAdmittedFilePolicy
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $AdmittedFile
    )

    Assert-FfmpegVendorArchivePathSafe -Path $AdmittedFile.archivePath
    Assert-FfmpegVendorSafeRelativePath -Path $AdmittedFile.destination -Context 'Admitted destination'
    Assert-FfmpegVendorCondition (-not $AdmittedFile.archivePath.EndsWith('.exe', [StringComparison]::OrdinalIgnoreCase)) 'Executable archive members cannot be admitted.'
    Assert-FfmpegVendorCondition (-not $AdmittedFile.archivePath.EndsWith('.lib', [StringComparison]::OrdinalIgnoreCase)) 'Static-library archive members cannot be admitted.'
    Assert-FfmpegVendorCondition (-not $AdmittedFile.archivePath.EndsWith('.a', [StringComparison]::OrdinalIgnoreCase)) 'Static-library archive members cannot be admitted.'
    Assert-FfmpegVendorCondition (-not $AdmittedFile.archivePath.EndsWith('.o', [StringComparison]::OrdinalIgnoreCase)) 'Object-file archive members cannot be admitted.'
    Assert-FfmpegVendorCondition (-not $AdmittedFile.archivePath.EndsWith('.zip', [StringComparison]::OrdinalIgnoreCase)) 'Nested archives cannot be admitted.'
    Assert-FfmpegVendorCondition ($AdmittedFile.kind -cin @('shared-library', 'license')) 'Admitted member has an unsupported kind.'
    if ($AdmittedFile.kind -ceq 'shared-library')
    {
        Assert-FfmpegVendorCondition ($AdmittedFile.archivePath.EndsWith('.dll', [StringComparison]::Ordinal) -and $AdmittedFile.destination.EndsWith('.dll', [StringComparison]::Ordinal)) 'A shared-library admission must end in lowercase .dll.'
    }
    if ($AdmittedFile.kind -ceq 'license')
    {
        Assert-FfmpegVendorCondition ($AdmittedFile.destination -ceq 'notices/LGPL-3.0-or-later.txt') 'License admission destination changed.'
    }
}

function Assert-FfmpegVendorZip
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [string] $RepositoryRoot
    )

    $resolvedZip = Resolve-FfmpegVendorLocalZipInput -ZipPath $ZipPath
    Assert-FfmpegVendorLibraryProfile -Lock $Lock
    Assert-FfmpegVendorAbiProfile -Lock $Lock
    Assert-FfmpegVendorFileHash -Path $resolvedZip -Length $Lock.archive.length -Sha256 $Lock.archive.sha256 -Context 'Approved vendor ZIP'
    if ([string]::IsNullOrWhiteSpace($RepositoryRoot))
    {
        $RepositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    }
    [string[]] $expectedEntries = Read-FfmpegVendorArchiveEntryAllowlist -Lock $Lock -RepositoryRoot $RepositoryRoot
    foreach ($admitted in $Lock.archive.admittedFiles)
    {
        Assert-FfmpegVendorAdmittedFilePolicy -AdmittedFile $admitted
    }

    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::OpenRead($resolvedZip)
    try
    {
        $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        $folded = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        foreach ($entry in $archive.Entries)
        {
            $isDirectory = $entry.FullName.EndsWith('/')
            Assert-FfmpegVendorArchivePathSafe -Path $entry.FullName -IsDirectory $isDirectory
            Assert-FfmpegVendorCondition ($seen.Add($entry.FullName)) "ZIP has exact duplicate member '$($entry.FullName)'."
            Assert-FfmpegVendorCondition ($folded.Add($entry.FullName)) "ZIP has a case-alias duplicate member '$($entry.FullName)'."
            $memberPath = $entry.FullName.TrimEnd('/')
            Assert-FfmpegVendorCondition ($memberPath -ceq $Lock.archive.rootEntry -or $memberPath.StartsWith($Lock.archive.rootEntry + '/', [StringComparison]::Ordinal)) "ZIP member escapes approved root: '$($entry.FullName)'."
            if (-not $isDirectory)
            {
                $unixMode = ($entry.ExternalAttributes -shr 16) -band 0xF000
                Assert-FfmpegVendorCondition ($unixMode -ne 0xA000) "ZIP member '$($entry.FullName)' is a symbolic link."
            }
        }
        [string[]] $actualEntries = @($archive.Entries | ForEach-Object FullName)
        Assert-FfmpegVendorArchiveEntries -Actual $actualEntries -Expected $expectedEntries

        $libraryBytes = @{}
        foreach ($admitted in $Lock.archive.admittedFiles)
        {
            $matches = @($archive.Entries | Where-Object { $_.FullName -ceq $admitted.archivePath -and -not $_.FullName.EndsWith('/') })
            Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Approved ZIP member '$($admitted.archivePath)' is not unique."
            Assert-FfmpegVendorCondition ($matches[0].Length -eq $admitted.length) "Approved ZIP member '$($admitted.archivePath)' has the wrong length."
            $stream = $matches[0].Open()
            $memory = [IO.MemoryStream]::new([int] $matches[0].Length)
            try
            {
                $stream.CopyTo($memory)
                [byte[]] $bytes = $memory.ToArray()
            }
            finally
            {
                $memory.Dispose()
                $stream.Dispose()
            }
            Assert-FfmpegVendorCondition ((Get-FfmpegVendorSha256 -Bytes $bytes) -ceq $admitted.sha256) "Approved ZIP member '$($admitted.archivePath)' has the wrong SHA-256."
            if ($admitted.kind -ceq 'shared-library')
            {
                $library = @($Lock.libraries | Where-Object { $_.fileName -ceq [IO.Path]::GetFileName($admitted.destination) })
                Assert-FfmpegVendorCondition ($library.Count -eq 1) "Admitted library '$($admitted.destination)' is not uniquely defined."
                $libraryBytes[$library[0].fileName] = $bytes
            }
            elseif ($admitted.kind -ceq 'license')
            {
                $licenseRecord = @($Lock.legal.files | Where-Object path -ceq $admitted.destination)
                Assert-FfmpegVendorCondition ($licenseRecord.Count -eq 1) "Admitted license destination '$($admitted.destination)' is not uniquely represented in legal files."
                Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $licenseRecord[0] -Lock $Lock -Context "Approved ZIP license '$($admitted.archivePath)'"
            }
        }
        Assert-FfmpegVendorLibrariesFromBytes -LibraryBytes $libraryBytes -Lock $Lock
    }
    finally
    {
        $archive.Dispose()
    }
}

function Copy-FfmpegVendorAdmittedArchiveBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [object] $AdmittedFile
    )

    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try
    {
        $matches = @($archive.Entries | Where-Object { $_.FullName -ceq $AdmittedFile.archivePath })
        Assert-FfmpegVendorCondition ($matches.Count -eq 1) "ZIP member '$($AdmittedFile.archivePath)' is not unique."
        $stream = $matches[0].Open()
        $memory = [IO.MemoryStream]::new([int] $matches[0].Length)
        try
        {
            $stream.CopyTo($memory)
            return $memory.ToArray()
        }
        finally
        {
            $memory.Dispose()
            $stream.Dispose()
        }
    }
    finally
    {
        $archive.Dispose()
    }
}

function Invoke-FfmpegVendorExpectedFailure
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Name,
        [Parameter(Mandatory = $true)]
        [string] $ExpectedMessage,
        [Parameter(Mandatory = $true)]
        [scriptblock] $Action
    )

    try
    {
        & $Action
    }
    catch
    {
        [string] $actualMessage = $_.Exception.Message
        if ($actualMessage -cne $ExpectedMessage)
        {
            throw "FFmpeg vendor negative matrix failed: '$Name' failed with '$actualMessage', expected '$ExpectedMessage'."
        }
        return
    }
    throw "FFmpeg vendor negative matrix failed: '$Name' did not fail."
}

function Copy-FfmpegVendorJsonObject
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Value
    )

    return ConvertFrom-Json -InputObject (ConvertTo-Json -InputObject $Value -Depth 100) -Depth 100 -DateKind String
}

function Copy-FfmpegVendorPeMetadataForTest
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Metadata
    )

    return [pscustomobject] @{
        Machine = $Metadata.Machine
        OptionalMagic = $Metadata.OptionalMagic
        ImageBase = $Metadata.ImageBase
        Subsystem = $Metadata.Subsystem
        Characteristics = $Metadata.Characteristics
        DllCharacteristics = $Metadata.DllCharacteristics
        Timestamp = $Metadata.Timestamp
        Exports = @($Metadata.Exports)
        Imports = @($Metadata.Imports)
    }
}

function New-FfmpegVendorZipFixture
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot,
        [Parameter(Mandatory = $true)]
        [string] $FixtureRoot,
        [Parameter(Mandatory = $true)]
        [string] $ZipPath
    )

    [string[]] $entries = Read-FfmpegVendorArchiveEntryAllowlist -Lock $Lock -RepositoryRoot $RepositoryRoot
    $fixtureBoundaryRoot = [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($FixtureRoot))
    $fixturePath = New-FfmpegVendorSafeDirectory -Path $FixtureRoot -BoundaryRoot $fixtureBoundaryRoot
    $allowlistSource = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath $Lock.archive.entryAllowlist.path
    $allowlistRelative = $Lock.archive.entryAllowlist.path -replace '/', [IO.Path]::DirectorySeparatorChar
    $allowlistTarget = Join-Path $fixturePath $allowlistRelative
    Copy-FfmpegVendorFile -SourcePath $allowlistSource -DestinationPath $allowlistTarget -SourceBoundaryRoot $RepositoryRoot -DestinationBoundaryRoot $fixtureBoundaryRoot -Overwrite

    $admittedByPath = [Collections.Generic.Dictionary[string, object]]::new([StringComparer]::Ordinal)
    foreach ($admitted in $Lock.archive.admittedFiles)
    {
        $admittedByPath.Add($admitted.archivePath, $admitted)
    }

    $projectRoot = Join-Path $RepositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $zipPathFull = [IO.Path]::GetFullPath($ZipPath)
    Assert-FfmpegVendorNoReparseDestination -Path $zipPathFull
    [void] (New-FfmpegVendorSafeDirectory -Path ([IO.Path]::GetDirectoryName($zipPathFull)) -BoundaryRoot $fixtureBoundaryRoot)
    Assert-FfmpegVendorNoReparseDestination -Path $zipPathFull
    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::Open($zipPathFull, [IO.Compression.ZipArchiveMode]::Create)
    try
    {
        foreach ($entryPath in $entries)
        {
            $entry = $archive.CreateEntry($entryPath, [IO.Compression.CompressionLevel]::Optimal)
            if ($entryPath.EndsWith('/'))
            {
                continue
            }

            [byte[]] $bytes = [byte[]]::new(0)
            if ($admittedByPath.ContainsKey($entryPath))
            {
                $admitted = $admittedByPath[$entryPath]
                $sourcePath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $admitted.destination
                $bytes = [IO.File]::ReadAllBytes($sourcePath)
                if ($admitted.kind -ceq 'license')
                {
                    $bytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bytes -Context "Fixture ZIP license '$($admitted.archivePath)'"
                }
            }

            $stream = $entry.Open()
            try
            {
                $stream.Write($bytes, 0, $bytes.Length)
            }
            finally
            {
                $stream.Dispose()
            }
        }
    }
    finally
    {
        $archive.Dispose()
        Assert-FfmpegVendorNoReparsePath -Path $zipPathFull
    }
}

function Read-FfmpegVendorZipFixtureEntry
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [string] $EntryPath
    )

    Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try
    {
        $matches = @($archive.Entries | Where-Object FullName -ceq $EntryPath)
        Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Fixture ZIP member '$EntryPath' is not unique."
        $stream = $matches[0].Open()
        $memory = [IO.MemoryStream]::new([int] $matches[0].Length)
        try
        {
            $stream.CopyTo($memory)
            return $memory.ToArray()
        }
        finally
        {
            $memory.Dispose()
            $stream.Dispose()
        }
    }
    finally
    {
        $archive.Dispose()
        Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    }
}

function Write-FfmpegVendorZipFixtureEntry
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [string] $EntryPath,
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes
    )

    Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::Open($ZipPath, [IO.Compression.ZipArchiveMode]::Update)
    try
    {
        $matches = @($archive.Entries | Where-Object FullName -ceq $EntryPath)
        Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Fixture ZIP member '$EntryPath' is not unique."
        $stream = $matches[0].Open()
        try
        {
            $stream.SetLength(0)
            $stream.Write($Bytes, 0, $Bytes.Length)
            $stream.Flush()
        }
        finally
        {
            $stream.Dispose()
        }
    }
    finally
    {
        $archive.Dispose()
        Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    }
}

function Add-FfmpegVendorZipFixtureEntry
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [string] $EntryPath,
        [byte[]] $Bytes = [byte[]]::new(0)
    )

    Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::Open($ZipPath, [IO.Compression.ZipArchiveMode]::Update)
    try
    {
        Assert-FfmpegVendorCondition (@($archive.Entries | Where-Object FullName -ceq $EntryPath).Count -eq 0) "Fixture ZIP member '$EntryPath' already exists."
        $entry = $archive.CreateEntry($EntryPath, [IO.Compression.CompressionLevel]::Optimal)
        $stream = $entry.Open()
        try
        {
            $stream.Write($Bytes, 0, $Bytes.Length)
        }
        finally
        {
            $stream.Dispose()
        }
    }
    finally
    {
        $archive.Dispose()
        Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    }
}

function Remove-FfmpegVendorZipFixtureEntry
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [string] $EntryPath
    )

    Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    Add-Type -AssemblyName System.IO.Compression
    $archive = [IO.Compression.ZipFile]::Open($ZipPath, [IO.Compression.ZipArchiveMode]::Update)
    try
    {
        $matches = @($archive.Entries | Where-Object FullName -ceq $EntryPath)
        Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Fixture ZIP member '$EntryPath' is not unique."
        $matches[0].Delete()
    }
    finally
    {
        $archive.Dispose()
        Assert-FfmpegVendorNoReparsePath -Path $ZipPath
    }
}

function Set-FfmpegVendorFixtureArchiveIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $ZipPath
    )

    $Lock.archive.length = [long] (Get-Item -LiteralPath $ZipPath).Length
    $Lock.archive.sha256 = Get-FfmpegVendorFileHash -Path $ZipPath
}

function Set-FfmpegVendorFixtureAdmittedIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $ArchivePath,
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes
    )

    $matches = @($Lock.archive.admittedFiles | Where-Object archivePath -ceq $ArchivePath)
    Assert-FfmpegVendorCondition ($matches.Count -eq 1) "Fixture admitted member '$ArchivePath' is not unique."
    $matches[0].length = [long] $Bytes.LongLength
    $matches[0].sha256 = Get-FfmpegVendorSha256 -Bytes $Bytes
    if ($matches[0].kind -ceq 'license')
    {
        $legalMatches = @($Lock.legal.files | Where-Object path -ceq $matches[0].destination)
        Assert-FfmpegVendorCondition ($legalMatches.Count -eq 1) "Fixture legal record '$($matches[0].destination)' is not unique."
        [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $Bytes -Context "Fixture legal record '$($matches[0].destination)'"
        $legalMatches[0].length = [long] $canonical.LongLength
        $legalMatches[0].sha256 = Get-FfmpegVendorSha256 -Bytes $canonical
    }
}

function Replace-FfmpegVendorAsciiBytes
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $Original,
        [Parameter(Mandatory = $true)]
        [string] $Replacement
    )

    [byte[]] $originalBytes = [Text.Encoding]::ASCII.GetBytes($Original)
    [byte[]] $replacementBytes = [Text.Encoding]::ASCII.GetBytes($Replacement)
    Assert-FfmpegVendorCondition ($originalBytes.Length -eq $replacementBytes.Length) "Fixture replacement for '$Original' has a different byte length."
    $offsets = [Collections.Generic.List[int]]::new()
    for ($offset = 0; $offset -le $Bytes.Length - $originalBytes.Length; $offset++)
    {
        $matches = $true
        for ($index = 0; $index -lt $originalBytes.Length; $index++)
        {
            if ($Bytes[$offset + $index] -ne $originalBytes[$index])
            {
                $matches = $false
                break
            }
        }
        if ($matches)
        {
            $offsets.Add($offset)
        }
    }
    Assert-FfmpegVendorCondition ($offsets.Count -eq 1) "Fixture text '$Original' does not occur exactly once."
    [Array]::Copy($replacementBytes, 0, $Bytes, $offsets[0], $replacementBytes.Length)
}

function Invoke-FfmpegVendorNegativeMatrix
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot
    )

    Invoke-FfmpegVendorExpectedFailure -Name 'approved ZIP identity' -ExpectedMessage 'FFmpeg vendor verification failed: Unexpected approved ZIP SHA-256.' -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.archive.sha256 = '0' * 64
        Assert-FfmpegVendorApprovedProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'lock packageVersion key' -ExpectedMessage 'FFmpeg vendor verification failed: Negative lock JSON contains a forbidden packageVersion key.' -Action {
        Assert-FfmpegVendorIdentityText -Text '{"packageId":"Maomi.LLM.Runtime.Vision.Video.FFmpeg","packageVersion":"0.1.5"}' -Context 'Negative lock JSON'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'concrete NuGet package-version phrase' -ExpectedMessage "FFmpeg vendor verification failed: Negative legal identity contains a concrete NuGet package-version phrase for 'Maomi.LLM.Runtime.Vision.Video.FFmpeg'." -Action {
        Assert-FfmpegVendorIdentityText -Text 'NuGet package `Maomi.LLM.Runtime.Vision.Video.FFmpeg`, version `0.1.5`.' -Context 'Negative legal identity'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'legal offer packageVersion schema' -ExpectedMessage 'FFmpeg vendor verification failed: legal.offer has an unexpected property count.' -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.legal.offer | Add-Member -NotePropertyName packageVersion -NotePropertyValue '0.1.5'
        Assert-FfmpegVendorLockSchema -Lock $bad
    }

    $projectRoot = Join-Path $RepositoryRoot 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $firstLibrary = $Lock.libraries[0]
    $firstPath = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath ('src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/runtimes/win-x64/native/' + $firstLibrary.fileName)
    $metadata = Read-FfmpegVendorPeMetadata -Bytes ([IO.File]::ReadAllBytes($firstPath)) -Context 'negative-matrix PE fixture'
    [string[]] $vendoredNames = @($Lock.libraries | ForEach-Object fileName)

    $manifestText = New-FfmpegVendorManifestText -Lock $Lock
    [byte[]] $manifestCrLf = [Text.UTF8Encoding]::new($false).GetBytes($manifestText.Replace("`n", "`r`n"))
    Assert-FfmpegVendorManifestBytes -ActualBytes $manifestCrLf -Lock $Lock

    $lineEndingLegalFile = $Lock.legal.files[0]
    $lineEndingLegalPath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $lineEndingLegalFile.path
    [byte[]] $lineEndingLegalBytes = [IO.File]::ReadAllBytes($lineEndingLegalPath)
    [byte[]] $lineEndingLegalCanonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $lineEndingLegalBytes -Context 'CRLF legal line-ending test'
    $lineEndingLegalText = [Text.UTF8Encoding]::new($false, $true).GetString($lineEndingLegalCanonical)
    [byte[]] $lineEndingLegalCrLf = [Text.UTF8Encoding]::new($false).GetBytes($lineEndingLegalText.Replace("`n", "`r`n"))
    Assert-FfmpegVendorLegalFileBytes -Bytes $lineEndingLegalCrLf -FileLock $lineEndingLegalFile -Lock $Lock -Context 'CRLF legal line-ending test'

    Invoke-FfmpegVendorExpectedFailure -Name 'mixed line endings' -ExpectedMessage 'FFmpeg vendor verification failed: Negative mixed line endings mixes LF and CRLF line endings.' -Action {
        [byte[]] $bad = [Text.Encoding]::ASCII.GetBytes("first`r`nsecond`n")
        [void] (ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bad -Context 'Negative mixed line endings')
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'bare CR line ending' -ExpectedMessage 'FFmpeg vendor verification failed: Negative bare CR line ending contains a bare CR line ending.' -Action {
        [byte[]] $bad = [Text.Encoding]::ASCII.GetBytes("first`rsecond`n")
        [void] (ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bad -Context 'Negative bare CR line ending')
    }

    $sourceOfferFile = @($Lock.legal.files | Where-Object path -ceq 'notices/FFMPEG-SOURCE-OFFER.md')[0]
    $sourceOfferPath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $sourceOfferFile.path
    Invoke-FfmpegVendorExpectedFailure -Name 'version-coupled source offer' -ExpectedMessage 'FFmpeg vendor verification failed: Negative version-coupled source offer contains a concrete NuGet package-version phrase for ''Maomi.LLM.Runtime.Vision.Video.FFmpeg''.' -Action {
        [byte[]] $originalBytes = [IO.File]::ReadAllBytes($sourceOfferPath)
        $originalBytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $originalBytes -Context 'Negative version-coupled source offer'
        [byte[]] $suffixBytes = [Text.Encoding]::ASCII.GetBytes("`nNuGet package ``Maomi.LLM.Runtime.Vision.Video.FFmpeg``, version ``0.1.5``.`n")
        [byte[]] $bytes = [byte[]]::new($originalBytes.Length + $suffixBytes.Length)
        [Array]::Copy($originalBytes, 0, $bytes, 0, $originalBytes.Length)
        [Array]::Copy($suffixBytes, 0, $bytes, $originalBytes.Length, $suffixBytes.Length)
        $fileLock = Copy-FfmpegVendorJsonObject -Value $sourceOfferFile
        $fileLock.length = [long] $bytes.LongLength
        $fileLock.sha256 = Get-FfmpegVendorSha256 -Bytes $bytes
        Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $fileLock -Lock $Lock -Context 'Negative version-coupled source offer'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'PE machine' -ExpectedMessage "FFmpeg vendor verification failed: PE machine changed for '$($firstLibrary.fileName)'." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $bad.Machine = 0x14C
        Assert-FfmpegVendorPeMatches -Library $firstLibrary -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'missing dependency' -ExpectedMessage "FFmpeg vendor verification failed: vendored dependency graph for '$($firstLibrary.fileName)' has a different count." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $library = Copy-FfmpegVendorJsonObject -Value $firstLibrary
        $bad.Imports = @($bad.Imports | Where-Object { $_ -cne $firstLibrary.vendoredDependencies[0] })
        $library.imports = @($library.imports | Where-Object { $_ -cne $firstLibrary.vendoredDependencies[0] })
        Assert-FfmpegVendorPeMatches -Library $library -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'extra dependency' -ExpectedMessage "FFmpeg vendor verification failed: vendored dependency graph for '$($firstLibrary.fileName)' differs at index 1." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $library = Copy-FfmpegVendorJsonObject -Value $firstLibrary
        $bad.Imports = @($bad.Imports | ForEach-Object { if ($_ -ceq 'avutil-59.dll') { 'swscale-8.dll' } else { $_ } })
        $library.imports = @($library.imports | ForEach-Object { if ($_ -ceq 'avutil-59.dll') { 'swscale-8.dll' } else { $_ } })
        Assert-FfmpegVendorPeMatches -Library $library -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'unapproved dependency' -ExpectedMessage "FFmpeg vendor verification failed: '$($firstLibrary.fileName)' imports unapproved dependency 'zzcodec-61.dll'." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $library = Copy-FfmpegVendorJsonObject -Value $firstLibrary
        $bad.Imports = @($bad.Imports | ForEach-Object { if ($_ -ceq 'avcodec-61.dll') { 'zzcodec-61.dll' } else { $_ } })
        $library.imports = @($library.imports | ForEach-Object { if ($_ -ceq 'avcodec-61.dll') { 'zzcodec-61.dll' } else { $_ } })
        $library.vendoredDependencies = @($library.vendoredDependencies | Where-Object { $_ -cne 'avcodec-61.dll' })
        Assert-FfmpegVendorPeMatches -Library $library -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'missing export' -ExpectedMessage "FFmpeg vendor verification failed: '$($firstLibrary.fileName)' is missing required export '$($firstLibrary.requiredExports[0])'." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $bad.Exports = @($bad.Exports | ForEach-Object { if ($_ -ceq $firstLibrary.requiredExports[0]) { 'av_find_best_strean' } else { $_ } })
        Assert-FfmpegVendorPeMatches -Library $firstLibrary -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'forbidden export' -ExpectedMessage "FFmpeg vendor verification failed: '$($firstLibrary.fileName)' exposes forbidden export 'av_register_all'." -Action {
        $bad = Copy-FfmpegVendorPeMetadataForTest -Metadata $metadata
        $bad.Exports = @($bad.Exports | ForEach-Object { if ($_ -ceq 'av_codec_get_id') { 'av_register_all' } else { $_ } })
        Assert-FfmpegVendorPeMatches -Library $firstLibrary -Metadata $bad -VendoredNames $vendoredNames
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'ABI struct size' -ExpectedMessage "FFmpeg vendor verification failed: ABI size changed for 'AVStream'." -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.abi.types[1].size = 240
        Assert-FfmpegVendorAbiProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'ABI field offset' -ExpectedMessage "FFmpeg vendor verification failed: ABI offset changed for 'AVStream.start_time'." -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.abi.types[1].fields[4].offset = 41
        Assert-FfmpegVendorAbiProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'ABI URL field offset' -ExpectedMessage "FFmpeg vendor verification failed: ABI offset changed for 'AVFormatContext.url'." -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.abi.types[0].fields[2].offset = 89
        Assert-FfmpegVendorAbiProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'ABI enum value' -ExpectedMessage 'FFmpeg vendor verification failed: ABI display-matrix enum value changed.' -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.abi.enums[0].members[0].value = 6
        Assert-FfmpegVendorAbiProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'ABI constant value' -ExpectedMessage "FFmpeg vendor verification failed: ABI constant value changed for 'AV_PKT_FLAG_KEY'." -Action {
        $bad = Copy-FfmpegVendorJsonObject -Value $Lock
        $bad.abi.constants[0].value = 3
        Assert-FfmpegVendorAbiProfile -Lock $bad
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'configuration exact text' -ExpectedMessage 'FFmpeg vendor verification failed: negative capability exact text does not match the locked exact text.' -Action {
        $configuration = [pscustomobject] @{ Text = $Lock.capabilities.configuration.text + ' ' }
        $configuration | Add-Member -NotePropertyName Sha256 -NotePropertyValue $Lock.capabilities.configuration.sha256
        Assert-FfmpegVendorConfiguration -ConfigurationLock $Lock.capabilities.configuration -Configuration $configuration -Context 'negative capability exact text'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'configuration hash' -ExpectedMessage 'FFmpeg vendor verification failed: negative capability hash SHA-256 does not match the lock.' -Action {
        $configuration = [pscustomobject] @{
            Text = $Lock.capabilities.configuration.text
            Sha256 = '0' * 64
        }
        Assert-FfmpegVendorConfiguration -ConfigurationLock $Lock.capabilities.configuration -Configuration $configuration -Context 'negative capability hash'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'configuration required token' -ExpectedMessage "FFmpeg vendor verification failed: negative capability required token is missing marker '--enable-libaom'." -Action {
        $configurationLock = Copy-FfmpegVendorJsonObject -Value $Lock.capabilities.configuration
        $configurationLock.text = $configurationLock.text.Replace('--enable-libaom', '--enable-libaon')
        $configurationLock.sha256 = Get-FfmpegVendorSha256 -Bytes ([Text.Encoding]::ASCII.GetBytes($configurationLock.text))
        $configuration = [pscustomobject] @{
            Text = $configurationLock.text
            Sha256 = $configurationLock.sha256
        }
        Assert-FfmpegVendorConfiguration -ConfigurationLock $configurationLock -Configuration $configuration -Context 'negative capability required token'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'configuration forbidden token' -ExpectedMessage "FFmpeg vendor verification failed: negative capability forbidden token contains forbidden token '--enable-gpl'." -Action {
        $configurationLock = Copy-FfmpegVendorJsonObject -Value $Lock.capabilities.configuration
        $configurationLock.text += ' --enable-gpl'
        $configurationLock.sha256 = Get-FfmpegVendorSha256 -Bytes ([Text.Encoding]::ASCII.GetBytes($configurationLock.text))
        $configuration = [pscustomobject] @{
            Text = $configurationLock.text
            Sha256 = $configurationLock.sha256
        }
        Assert-FfmpegVendorConfiguration -ConfigurationLock $configurationLock -Configuration $configuration -Context 'negative capability forbidden token'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'duplicate configuration' -ExpectedMessage 'FFmpeg vendor verification failed: negative duplicate configuration does not contain exactly one FFmpeg configuration string.' -Action {
        [byte[]] $configurationBytes = [Text.Encoding]::ASCII.GetBytes($Lock.capabilities.configuration.text)
        [byte[]] $combined = [byte[]]::new($configurationBytes.Length * 2 + 2)
        [Array]::Copy($configurationBytes, 0, $combined, 0, $configurationBytes.Length)
        [Array]::Copy($configurationBytes, 0, $combined, $configurationBytes.Length + 1, $configurationBytes.Length)
        [void] (Get-FfmpegVendorEmbeddedConfiguration -Bytes $combined -Context 'negative duplicate configuration')
    }

    foreach ($legalFile in $Lock.legal.files)
    {
        $caseName = "legal marker $($legalFile.path)"
        $marker = switch ($legalFile.path)
        {
            'notices/FFMPEG-COPYRIGHT.txt' { $Lock.identity.sourceRevision }
            'notices/FFMPEG-SOURCE-OFFER.md' { 'Corresponding Source' }
            'notices/LGPL-3.0-or-later.txt' { 'GNU LESSER GENERAL PUBLIC LICENSE' }
            'notices/GPL-3.0-or-later.txt' { 'GNU GENERAL PUBLIC LICENSE' }
        }
        $replacement = 'x' + $marker.Substring(1)
        Invoke-FfmpegVendorExpectedFailure -Name $caseName -ExpectedMessage "FFmpeg vendor verification failed: $caseName is missing marker '$marker'." -Action {
            $legalPath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $legalFile.path
            [byte[]] $bytes = [IO.File]::ReadAllBytes($legalPath)
            Replace-FfmpegVendorAsciiBytes -Bytes $bytes -Original $marker -Replacement $replacement
            $fileLock = Copy-FfmpegVendorJsonObject -Value $legalFile
            [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bytes -Context $caseName
            $fileLock.length = [long] $canonical.LongLength
            $fileLock.sha256 = Get-FfmpegVendorSha256 -Bytes $canonical
            Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $fileLock -Lock $Lock -Context $caseName
        }
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'LGPL 2.1 marker injection' -ExpectedMessage 'FFmpeg vendor verification failed: negative LGPL marker still contains the LGPL 2.1 header.' -Action {
        $legalFile = @($Lock.legal.files | Where-Object path -ceq 'notices/LGPL-3.0-or-later.txt')[0]
        $legalPath = Get-FfmpegVendorExactCasePath -Root $projectRoot -RelativePath $legalFile.path
        [byte[]] $originalBytes = [IO.File]::ReadAllBytes($legalPath)
        $originalBytes = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $originalBytes -Context 'negative LGPL marker'
        [byte[]] $suffixBytes = [Text.Encoding]::ASCII.GetBytes("`nVersion 2.1, February 1999`n")
        [byte[]] $bytes = [byte[]]::new($originalBytes.Length + $suffixBytes.Length)
        [Array]::Copy($originalBytes, 0, $bytes, 0, $originalBytes.Length)
        [Array]::Copy($suffixBytes, 0, $bytes, $originalBytes.Length, $suffixBytes.Length)
        $fileLock = Copy-FfmpegVendorJsonObject -Value $legalFile
        [byte[]] $canonical = ConvertTo-FfmpegVendorCanonicalLfBytes -Bytes $bytes -Context 'negative LGPL marker'
        $fileLock.length = [long] $canonical.LongLength
        $fileLock.sha256 = Get-FfmpegVendorSha256 -Bytes $canonical
        Assert-FfmpegVendorLegalFileBytes -Bytes $bytes -FileLock $fileLock -Lock $Lock -Context 'negative LGPL marker'
    }

    foreach ($suffix in @('.exe', '.lib', '.a', '.o'))
    {
        $expected = switch ($suffix)
        {
            '.exe' { 'Executable archive members cannot be admitted.' }
            '.lib' { 'Static-library archive members cannot be admitted.' }
            '.a' { 'Static-library archive members cannot be admitted.' }
            '.o' { 'Object-file archive members cannot be admitted.' }
        }
        Invoke-FfmpegVendorExpectedFailure -Name "executable/static candidate $suffix" -ExpectedMessage "FFmpeg vendor verification failed: $expected" -Action {
            $bad = [pscustomobject] @{
                archivePath = 'root/bin/ffmpeg' + $suffix
                destination = 'runtimes/win-x64/native/ffmpeg' + $suffix
                kind = 'shared-library'
                length = 1
                sha256 = '0' * 64
            }
            Assert-FfmpegVendorAdmittedFilePolicy -AdmittedFile $bad
        }
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'wildcard' -ExpectedMessage 'FFmpeg vendor verification failed: negative wildcard cannot contain wildcard syntax.' -Action {
        Assert-FfmpegVendorSafeRelativePath -Path 'runtimes/win-x64/native/*.dll' -Context 'negative wildcard'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'unlisted file' -ExpectedMessage 'FFmpeg vendor verification failed: negative file list has missing or extra entries.' -Action {
        Assert-FfmpegVendorExactStringSet -Actual @('avformat-61.dll', 'unlisted.dll') -Expected @('avformat-61.dll') -Context 'negative file list'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'URL input' -ExpectedMessage 'FFmpeg vendor verification failed: Vendor ZIP input must be a local file path.' -Action {
        Resolve-FfmpegVendorLocalZipInput -ZipPath 'https://example.invalid/ffmpeg.zip'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'UNC input' -ExpectedMessage 'FFmpeg vendor verification failed: Vendor ZIP input cannot be UNC or network-rooted.' -Action {
        Resolve-FfmpegVendorLocalZipInput -ZipPath '\\server\share\ffmpeg.zip'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'drive-relative input' -ExpectedMessage 'FFmpeg vendor verification failed: Vendor ZIP input cannot be drive-relative.' -Action {
        Resolve-FfmpegVendorLocalZipInput -ZipPath 'C:ffmpeg.zip'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'file URI host' -ExpectedMessage 'FFmpeg vendor verification failed: Vendor ZIP input must be an absolute local file URI.' -Action {
        Resolve-FfmpegVendorLocalZipInput -ZipPath 'file://server/share/ffmpeg.zip'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'manifest' -ExpectedMessage 'FFmpeg vendor verification failed: FFMPEG-VENDOR-MANIFEST.json does not match deterministic generated text.' -Action {
        [byte[]] $bad = [Text.UTF8Encoding]::new($false).GetBytes((New-FfmpegVendorManifestText -Lock $Lock) + " `n")
        Assert-FfmpegVendorManifestBytes -ActualBytes $bad -Lock $Lock
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'manifest packageVersion key' -ExpectedMessage 'FFmpeg vendor verification failed: FFMPEG-VENDOR-MANIFEST.json contains a forbidden packageVersion key.' -Action {
        $manifestText = New-FfmpegVendorManifestText -Lock $Lock
        $manifestText = $manifestText.Replace('  "packageId": "Maomi.LLM.Runtime.Vision.Video.FFmpeg",', '  "packageId": "Maomi.LLM.Runtime.Vision.Video.FFmpeg",' + "`n" + '  "packageVersion": "0.1.5",')
        [byte[]] $bad = [Text.UTF8Encoding]::new($false).GetBytes($manifestText)
        Assert-FfmpegVendorManifestBytes -ActualBytes $bad -Lock $Lock
    }

    $abiConstantsPath = Get-FfmpegVendorExactCasePath -Root $RepositoryRoot -RelativePath $Lock.generated.abiConstants.path
    [byte[]] $abiConstantsBytes = [IO.File]::ReadAllBytes($abiConstantsPath)
    $abiConstantsText = New-FfmpegAbiConstantsText -Lock $Lock

    Invoke-FfmpegVendorExpectedFailure -Name 'generated ABI offset text' -ExpectedMessage 'FFmpeg vendor verification failed: FfmpegAbiConstants.g.cs does not match deterministic generated text.' -Action {
        [byte[]] $bad = $abiConstantsBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $bad -Original 'AvStreamStartTimeOffset = 40' -Replacement 'AvStreamStartTimeOffset = 41'
        Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $bad -ExpectedText $abiConstantsText -ExpectedHash $Lock.generated.abiConstants.sha256 -Context 'FfmpegAbiConstants.g.cs'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'generated ABI URL offset text' -ExpectedMessage 'FFmpeg vendor verification failed: FfmpegAbiConstants.g.cs does not match deterministic generated text.' -Action {
        [byte[]] $bad = $abiConstantsBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $bad -Original 'AvFormatContextUrlOffset = 88' -Replacement 'AvFormatContextUrlOffset = 89'
        Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $bad -ExpectedText $abiConstantsText -ExpectedHash $Lock.generated.abiConstants.sha256 -Context 'FfmpegAbiConstants.g.cs'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'generated ABI enum text' -ExpectedMessage 'FFmpeg vendor verification failed: FfmpegAbiConstants.g.cs does not match deterministic generated text.' -Action {
        [byte[]] $bad = $abiConstantsBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $bad -Original 'AvPacketDataDisplayMatrix = 5' -Replacement 'AvPacketDataDisplayMatrix = 6'
        Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $bad -ExpectedText $abiConstantsText -ExpectedHash $Lock.generated.abiConstants.sha256 -Context 'FfmpegAbiConstants.g.cs'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'generated ABI constant text' -ExpectedMessage 'FFmpeg vendor verification failed: FfmpegAbiConstants.g.cs does not match deterministic generated text.' -Action {
        [byte[]] $bad = $abiConstantsBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $bad -Original 'AvPacketFlagKey = 1' -Replacement 'AvPacketFlagKey = 2'
        Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $bad -ExpectedText $abiConstantsText -ExpectedHash $Lock.generated.abiConstants.sha256 -Context 'FfmpegAbiConstants.g.cs'
    }

    Invoke-FfmpegVendorExpectedFailure -Name 'generated ABI hash' -ExpectedMessage 'FFmpeg vendor verification failed: FfmpegAbiConstants.g.cs SHA-256 does not match the lock.' -Action {
        Assert-FfmpegVendorUtf8GeneratedBytes -ActualBytes $abiConstantsBytes -ExpectedText $abiConstantsText -ExpectedHash ('0' * 64) -Context 'FfmpegAbiConstants.g.cs'
    }

    $temporaryRoot = Join-Path ([IO.Path]::GetTempPath()) ('maomi-ffmpeg-selftest-' + [guid]::NewGuid().ToString('N'))
    $fixtureRoot = Join-Path $temporaryRoot 'repository'
    $fixtureZip = Join-Path $temporaryRoot 'approved-fixture.zip'
    $mutationZip = Join-Path $temporaryRoot 'mutation.zip'
    try
    {
        [void] (New-FfmpegVendorSafeDirectory -Path $fixtureRoot -BoundaryRoot $temporaryRoot)

        $redirectTarget = Join-Path $temporaryRoot 'redirect-target'
        $redirectLink = Join-Path $temporaryRoot 'redirect-link'
        [void] (New-FfmpegVendorSafeDirectory -Path $redirectTarget -BoundaryRoot $temporaryRoot)
        $redirectCreated = $false
        if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT)
        {
            New-Item -ItemType Junction -Path $redirectLink -Target $redirectTarget | Out-Null
            $redirectCreated = $true
        }
        else
        {
            try
            {
                New-Item -ItemType SymbolicLink -Path $redirectLink -Target $redirectTarget | Out-Null
                $redirectCreated = $true
            }
            catch
            {
                Write-Warning 'Skipping vendor reparse redirection self-test because symbolic links are unavailable.'
            }
        }
        try
        {
            if ($redirectCreated)
            {
                Invoke-FfmpegVendorExpectedFailure -Name 'destination reparse redirection' -ExpectedMessage "FFmpeg vendor verification failed: Reparse point is not allowed at '$redirectLink'." -Action {
                    Write-FfmpegVendorBytes -Path (Join-Path $redirectLink 'redirected.bin') -Bytes ([byte[]] @(1)) -BoundaryRoot $temporaryRoot
                }
                $redirectSource = Join-Path $temporaryRoot 'redirect-source.bin'
                Write-FfmpegVendorBytes -Path $redirectSource -Bytes ([byte[]] @(1)) -BoundaryRoot $temporaryRoot
                Invoke-FfmpegVendorExpectedFailure -Name 'directory reparse redirection' -ExpectedMessage "FFmpeg vendor verification failed: Reparse point is not allowed at '$redirectLink'." -Action {
                    New-FfmpegVendorSafeDirectory -Path (Join-Path $redirectLink 'redirected-directory') -BoundaryRoot $temporaryRoot
                }
                Invoke-FfmpegVendorExpectedFailure -Name 'copy reparse redirection' -ExpectedMessage "FFmpeg vendor verification failed: Reparse point is not allowed at '$redirectLink'." -Action {
                    Copy-FfmpegVendorFile -SourcePath $redirectSource -DestinationPath (Join-Path $redirectLink 'copied.bin') -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot
                }
                Invoke-FfmpegVendorExpectedFailure -Name 'move reparse redirection' -ExpectedMessage "FFmpeg vendor verification failed: Reparse point is not allowed at '$redirectLink'." -Action {
                    Move-FfmpegVendorPath -SourcePath $redirectSource -DestinationPath (Join-Path $redirectLink 'moved.bin') -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot
                }
                Invoke-FfmpegVendorExpectedFailure -Name 'removal reparse redirection' -ExpectedMessage "FFmpeg vendor verification failed: Reparse point is not allowed at '$redirectLink'." -Action {
                    Remove-FfmpegVendorSafePath -Path (Join-Path $redirectLink 'removed.bin') -BoundaryRoot $temporaryRoot
                }
            }
        }
        finally
        {
            if ($redirectCreated -and [IO.Directory]::Exists($redirectLink))
            {
                [IO.Directory]::Delete($redirectLink)
            }
        }

        $escapedWritePath = Join-Path ([IO.Path]::GetDirectoryName($temporaryRoot)) ('escaped-write-' + [guid]::NewGuid().ToString('N'))
        Invoke-FfmpegVendorExpectedFailure -Name 'write containment escape' -ExpectedMessage "FFmpeg vendor verification failed: Vendor file write path '$escapedWritePath' escapes mutation boundary '$temporaryRoot'." -Action {
            Write-FfmpegVendorBytes -Path $escapedWritePath -Bytes ([byte[]] @(1)) -BoundaryRoot $temporaryRoot
        }

        $transactionLive = Join-Path $temporaryRoot 'transaction-live.txt'
        $transactionWork = Join-Path $temporaryRoot 'transaction-work'
        $transactionStaged = Join-Path $transactionWork 'staging/transaction-staged.txt'
        Write-FfmpegVendorBytes -Path $transactionLive -Bytes ([Text.Encoding]::ASCII.GetBytes('original')) -BoundaryRoot $temporaryRoot
        Write-FfmpegVendorBytes -Path $transactionStaged -Bytes ([Text.Encoding]::ASCII.GetBytes('replacement')) -BoundaryRoot $transactionWork
        Invoke-FfmpegVendorExpectedFailure -Name 'transaction post-install rollback' -ExpectedMessage 'negative post-install verification' -Action {
            Invoke-FfmpegVendorAtomicReplace -Replacements @(
                [pscustomobject] @{
                    SourcePath = $transactionStaged
                    DestinationPath = $transactionLive
                }
            ) -TransactionRoot $transactionWork -DestinationRoot $temporaryRoot -PostInstall {
                throw 'negative post-install verification'
            }
        }
        Assert-FfmpegVendorCondition ([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($transactionLive)) -ceq 'original') 'Vendor transaction rollback did not restore the original file.'
        Assert-FfmpegVendorCondition (-not [IO.File]::Exists($transactionStaged)) 'Vendor transaction rollback unexpectedly restored the staging file.'
        Complete-FfmpegVendorTransactionCleanup -TransactionRoot $transactionWork -BoundaryRoot $temporaryRoot
        Assert-FfmpegVendorCondition (-not [IO.Directory]::Exists($transactionWork)) 'Complete vendor rollback transaction root was not removed.'

        $incompleteLive = Join-Path $temporaryRoot 'incomplete-live.txt'
        $incompleteWork = Join-Path $temporaryRoot 'incomplete-transaction'
        $incompleteStaged = Join-Path $incompleteWork 'staging/incomplete-staged.txt'
        $incompleteBackup = Join-Path $incompleteWork 'backups/000'
        $rollbackLock = [pscustomobject] @{ Stream = $null }
        Write-FfmpegVendorBytes -Path $incompleteLive -Bytes ([Text.Encoding]::ASCII.GetBytes('original')) -BoundaryRoot $temporaryRoot
        Write-FfmpegVendorBytes -Path $incompleteStaged -Bytes ([Text.Encoding]::ASCII.GetBytes('replacement')) -BoundaryRoot $incompleteWork
        $incompleteFailure = $null
        try
        {
            try
            {
                Invoke-FfmpegVendorAtomicReplace -Replacements @(
                    [pscustomobject] @{
                        SourcePath = $incompleteStaged
                        DestinationPath = $incompleteLive
                    }
                ) -TransactionRoot $incompleteWork -DestinationRoot $temporaryRoot -PostInstall {
                    $rollbackLock.Stream = [IO.File]::Open($incompleteBackup, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
                    throw 'negative incomplete rollback verification'
                }
                throw 'FFmpeg vendor negative matrix failed: incomplete rollback did not fail.'
            }
            catch
            {
                $incompleteFailure = $_
            }

            Assert-FfmpegVendorCondition (Test-FfmpegVendorIncompleteRollback -Failure $incompleteFailure) 'Incomplete vendor rollback was not marked for recovery retention.'
            Assert-FfmpegVendorCondition ($incompleteFailure.Exception.Message.Contains($incompleteWork)) 'Incomplete vendor rollback did not emit its recovery root.'
            $recoveryWarnings = @()
            Complete-FfmpegVendorTransactionCleanup -TransactionRoot $incompleteWork -BoundaryRoot $temporaryRoot -Failure $incompleteFailure -WarningVariable recoveryWarnings
            Assert-FfmpegVendorCondition ([IO.Directory]::Exists($incompleteWork)) 'Incomplete vendor rollback transaction root was removed.'
            Assert-FfmpegVendorCondition ([IO.File]::Exists($incompleteBackup)) 'Incomplete vendor rollback backup was removed.'
            Assert-FfmpegVendorCondition (@($recoveryWarnings | Where-Object { [string] $_ -clike ('*' + $incompleteWork + '*') }).Count -eq 1) 'Incomplete vendor rollback recovery warning did not identify the retained root.'
            $rollbackLock.Stream.Dispose()
            $rollbackLock.Stream = $null
            Assert-FfmpegVendorCondition ([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($incompleteBackup)) -ceq 'original') 'Incomplete vendor rollback backup contents changed.'
        }
        finally
        {
            if ($null -ne $rollbackLock.Stream)
            {
                $rollbackLock.Stream.Dispose()
            }
        }

        $outsideTransactionSource = Join-Path $temporaryRoot 'outside-transaction-source.txt'
        $outsideTransactionWork = Join-Path $temporaryRoot 'outside-transaction-work'
        $outsideTransactionDestination = Join-Path $temporaryRoot 'outside-transaction-destination.txt'
        Write-FfmpegVendorBytes -Path $outsideTransactionSource -Bytes ([byte[]] @(1)) -BoundaryRoot $temporaryRoot
        Write-FfmpegVendorBytes -Path $outsideTransactionDestination -Bytes ([byte[]] @(2)) -BoundaryRoot $temporaryRoot
        Invoke-FfmpegVendorExpectedFailure -Name 'transaction source containment' -ExpectedMessage "FFmpeg vendor verification failed: Vendor transaction source path '$outsideTransactionSource' escapes mutation boundary '$outsideTransactionWork'." -Action {
            Invoke-FfmpegVendorAtomicReplace -Replacements @(
                [pscustomobject] @{
                    SourcePath = $outsideTransactionSource
                    DestinationPath = $outsideTransactionDestination
                }
            ) -TransactionRoot $outsideTransactionWork -DestinationRoot $temporaryRoot -PostInstall { }
        }

        $outsideDestinationBoundary = Join-Path $temporaryRoot 'destination-boundary'
        $outsideDestinationWork = Join-Path $outsideDestinationBoundary 'transaction-work'
        $outsideDestinationSource = Join-Path $outsideDestinationWork 'staging/transaction-source.txt'
        $outsideDestinationPath = Join-Path $temporaryRoot 'outside-destination.txt'
        Write-FfmpegVendorBytes -Path $outsideDestinationSource -Bytes ([byte[]] @(1)) -BoundaryRoot $outsideDestinationWork
        Write-FfmpegVendorBytes -Path $outsideDestinationPath -Bytes ([byte[]] @(2)) -BoundaryRoot $temporaryRoot
        Invoke-FfmpegVendorExpectedFailure -Name 'transaction destination containment' -ExpectedMessage "FFmpeg vendor verification failed: Vendor transaction destination path '$outsideDestinationPath' escapes mutation boundary '$outsideDestinationBoundary'." -Action {
            Invoke-FfmpegVendorAtomicReplace -Replacements @(
                [pscustomobject] @{
                    SourcePath = $outsideDestinationSource
                    DestinationPath = $outsideDestinationPath
                }
            ) -TransactionRoot $outsideDestinationWork -DestinationRoot $outsideDestinationBoundary -PostInstall { }
        }

        if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT)
        {
            $lockedCleanupRoot = Join-Path $temporaryRoot 'locked-cleanup'
            $lockedCleanupFile = Join-Path $lockedCleanupRoot 'locked.txt'
            Write-FfmpegVendorBytes -Path $lockedCleanupFile -Bytes ([Text.Encoding]::ASCII.GetBytes('cleanup evidence')) -BoundaryRoot $temporaryRoot
            $cleanupLock = $null
            $primaryFailure = [InvalidOperationException]::new('negative primary ingest failure')
            try
            {
                $cleanupLock = [IO.File]::Open($lockedCleanupFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
                $cleanupFailure = $null
                try
                {
                    Complete-FfmpegVendorFailedTransactionCleanup -TransactionRoot $lockedCleanupRoot -BoundaryRoot $temporaryRoot -Failure $primaryFailure
                    throw 'FFmpeg vendor negative matrix failed: locked cleanup did not fail.'
                }
                catch
                {
                    $cleanupFailure = $_
                }
                Assert-FfmpegVendorCondition ([object]::ReferenceEquals($cleanupFailure.Exception.InnerException, $primaryFailure)) 'Cleanup failure did not preserve the original ingest exception.'
                Assert-FfmpegVendorCondition ($cleanupFailure.Exception.Message.Contains('negative primary ingest failure')) 'Cleanup failure diagnostics omitted the primary ingest failure.'
                Assert-FfmpegVendorCondition ($cleanupFailure.Exception.Message.Contains('Cleanup also failed')) 'Cleanup failure diagnostics omitted the cleanup failure.'
                Assert-FfmpegVendorCondition ($cleanupFailure.Exception.Message.Contains($lockedCleanupRoot)) 'Cleanup failure diagnostics omitted the recovery root.'
                Assert-FfmpegVendorCondition ([IO.Directory]::Exists($lockedCleanupRoot)) 'Locked cleanup recovery root was removed.'
                Assert-FfmpegVendorCondition ([IO.File]::Exists($lockedCleanupFile)) 'Locked cleanup evidence was removed.'
            }
            finally
            {
                if ($null -ne $cleanupLock)
                {
                    $cleanupLock.Dispose()
                }
            }
        }

        New-FfmpegVendorZipFixture -Lock $Lock -RepositoryRoot $RepositoryRoot -FixtureRoot $fixtureRoot -ZipPath $fixtureZip
        $fixtureLock = Copy-FfmpegVendorJsonObject -Value $Lock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $fixtureLock -ZipPath $fixtureZip
        Assert-FfmpegVendorZip -ZipPath $fixtureZip -Lock $fixtureLock -RepositoryRoot $fixtureRoot

        foreach ($suffix in @('.exe', '.lib', '.a', '.o'))
        {
            Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
            $extraPath = $Lock.archive.rootEntry + '/bin/negative' + $suffix
            Add-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $extraPath -Bytes ([byte[]] @(1))
            $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
            Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
            Invoke-FfmpegVendorExpectedFailure -Name "ZIP extra $suffix" -ExpectedMessage 'FFmpeg vendor verification failed: ZIP entry list has 225 entries, expected 224.' -Action {
                Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
            }
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        $missingPath = $Lock.archive.rootEntry + '/bin/ffmpeg.exe'
        Remove-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $missingPath
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP missing member' -ExpectedMessage 'FFmpeg vendor verification failed: ZIP entry list has 223 entries, expected 224.' -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath ($Lock.archive.rootEntry + '/bin/ffprobe.exe') -Bytes ([byte[]] @(77))
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        $bad.archive.length = [long] (Get-Item -LiteralPath $mutationZip).Length
        $actualArchiveHash = Get-FfmpegVendorFileHash -Path $mutationZip
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP whole hash' -ExpectedMessage "FFmpeg vendor verification failed: Approved vendor ZIP has SHA-256 $actualArchiveHash, expected $($fixtureLock.archive.sha256)." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        $firstAdmitted = $Lock.archive.admittedFiles[0]
        [byte[]] $firstMemberBytes = Read-FfmpegVendorZipFixtureEntry -ZipPath $fixtureZip -EntryPath $firstAdmitted.archivePath
        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $shortMemberBytes = [byte[]]::new($firstMemberBytes.Length - 1)
        [Array]::Copy($firstMemberBytes, $shortMemberBytes, $shortMemberBytes.Length)
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $firstAdmitted.archivePath -Bytes $shortMemberBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP member length' -ExpectedMessage "FFmpeg vendor verification failed: Approved ZIP member '$($firstAdmitted.archivePath)' has the wrong length." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $wrongHashBytes = $firstMemberBytes.Clone()
        $wrongHashBytes[0] = if ($wrongHashBytes[0] -eq 0) { 1 } else { 0 }
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $firstAdmitted.archivePath -Bytes $wrongHashBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP member hash' -ExpectedMessage "FFmpeg vendor verification failed: Approved ZIP member '$($firstAdmitted.archivePath)' has the wrong SHA-256." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $badMachineBytes = $firstMemberBytes.Clone()
        $peOffset = [int] (Read-FfmpegVendorUInt32 -Bytes $badMachineBytes -Offset 0x3C -Context 'negative PE machine fixture DOS e_lfanew')
        [Array]::Copy([BitConverter]::GetBytes([uint16] 0x14C), 0, $badMachineBytes, $peOffset + 4, 2)
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $firstAdmitted.archivePath -Bytes $badMachineBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $firstAdmitted.archivePath -Bytes $badMachineBytes
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP PE machine' -ExpectedMessage "FFmpeg vendor verification failed: PE machine changed for '$($firstLibrary.fileName)'." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $badDependencyBytes = $firstMemberBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $badDependencyBytes -Original 'avcodec-61.dll' -Replacement 'zzcodec-61.dll'
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $firstAdmitted.archivePath -Bytes $badDependencyBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $firstAdmitted.archivePath -Bytes $badDependencyBytes
        $bad.libraries[0].imports = @($bad.libraries[0].imports | ForEach-Object { if ($_ -ceq 'avcodec-61.dll') { 'zzcodec-61.dll' } else { $_ } })
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP PE missing dependency' -ExpectedMessage "FFmpeg vendor verification failed: vendored dependency graph for '$($firstLibrary.fileName)' has a different count." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $badExportBytes = $firstMemberBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $badExportBytes -Original 'av_find_best_stream' -Replacement 'av_find_best_strean'
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $firstAdmitted.archivePath -Bytes $badExportBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $firstAdmitted.archivePath -Bytes $badExportBytes
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP PE required export' -ExpectedMessage "FFmpeg vendor verification failed: '$($firstLibrary.fileName)' is missing required export 'av_find_best_stream'." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        $configurationAdmitted = @($Lock.archive.admittedFiles | Where-Object destination -ceq 'runtimes/win-x64/native/avutil-59.dll')[0]
        [byte[]] $configurationBytes = Read-FfmpegVendorZipFixtureEntry -ZipPath $fixtureZip -EntryPath $configurationAdmitted.archivePath
        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $badConfigurationBytes = $configurationBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $badConfigurationBytes -Original '--enable-libaom' -Replacement '--enable-libaon'
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $configurationAdmitted.archivePath -Bytes $badConfigurationBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $configurationAdmitted.archivePath -Bytes $badConfigurationBytes
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP configuration exact text' -ExpectedMessage 'FFmpeg vendor verification failed: embedded FFmpeg configuration does not match the locked exact text.' -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $duplicateConfigurationText = [Text.Encoding]::ASCII.GetBytes($Lock.capabilities.configuration.text)
        [byte[]] $duplicateConfigurationBytes = [byte[]]::new($configurationBytes.Length + $duplicateConfigurationText.Length + 1)
        [Array]::Copy($configurationBytes, 0, $duplicateConfigurationBytes, 0, $configurationBytes.Length)
        [Array]::Copy($duplicateConfigurationText, 0, $duplicateConfigurationBytes, $configurationBytes.Length + 1, $duplicateConfigurationText.Length)
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $configurationAdmitted.archivePath -Bytes $duplicateConfigurationBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $configurationAdmitted.archivePath -Bytes $duplicateConfigurationBytes
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP duplicate configuration' -ExpectedMessage 'FFmpeg vendor verification failed: embedded FFmpeg configuration does not contain exactly one FFmpeg configuration string.' -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }

        $licenseAdmitted = @($Lock.archive.admittedFiles | Where-Object kind -ceq 'license')[0]
        [byte[]] $licenseBytes = Read-FfmpegVendorZipFixtureEntry -ZipPath $fixtureZip -EntryPath $licenseAdmitted.archivePath
        Copy-FfmpegVendorFile -SourcePath $fixtureZip -DestinationPath $mutationZip -SourceBoundaryRoot $temporaryRoot -DestinationBoundaryRoot $temporaryRoot -Overwrite
        [byte[]] $badLicenseBytes = $licenseBytes.Clone()
        Replace-FfmpegVendorAsciiBytes -Bytes $badLicenseBytes -Original 'GNU LESSER GENERAL PUBLIC LICENSE' -Replacement 'GNU LESSER GENERAL PUBLIC LICENSx'
        Write-FfmpegVendorZipFixtureEntry -ZipPath $mutationZip -EntryPath $licenseAdmitted.archivePath -Bytes $badLicenseBytes
        $bad = Copy-FfmpegVendorJsonObject -Value $fixtureLock
        Set-FfmpegVendorFixtureArchiveIdentity -Lock $bad -ZipPath $mutationZip
        Set-FfmpegVendorFixtureAdmittedIdentity -Lock $bad -ArchivePath $licenseAdmitted.archivePath -Bytes $badLicenseBytes
        Invoke-FfmpegVendorExpectedFailure -Name 'ZIP legal marker' -ExpectedMessage "FFmpeg vendor verification failed: Approved ZIP license '$($licenseAdmitted.archivePath)' is missing marker 'GNU LESSER GENERAL PUBLIC LICENSE'." -Action {
            Assert-FfmpegVendorZip -ZipPath $mutationZip -Lock $bad -RepositoryRoot $fixtureRoot
        }
    }
    finally
    {
        Remove-FfmpegVendorSafePath -Path $temporaryRoot -BoundaryRoot ([IO.Path]::GetDirectoryName($temporaryRoot))
    }
}

function Invoke-FfmpegVendorVerification
{
    param(
        [switch] $RunSelfTest
    )

    $repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $lockPath = Join-Path $PSScriptRoot 'ffmpeg-vendor.lock.json'
    $lock = Read-FfmpegVendorLock -Path $lockPath
    Assert-FfmpegVendorPayload -Lock $lock -RepositoryRoot $repositoryRoot
    if ($RunSelfTest)
    {
        Invoke-FfmpegVendorNegativeMatrix -Lock $lock -RepositoryRoot $repositoryRoot
        Write-Host 'PASS FFmpeg vendor negative matrix.'
    }
    else
    {
        Write-Host 'PASS FFmpeg vendor payload.'
    }
}

function Get-FfmpegVendorLock
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    return Read-FfmpegVendorLock -Path $Path
}

function Resolve-FfmpegLocalZipPath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath
    )

    return Resolve-FfmpegVendorLocalZipInput -ZipPath $ZipPath
}

function Assert-FfmpegLock
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorLockSchema -Lock $Lock
    Assert-FfmpegVendorApprovedProfile -Lock $Lock
    Assert-FfmpegVendorLibraryProfile -Lock $Lock
    Assert-FfmpegVendorAbiProfile -Lock $Lock
}

function Assert-FfmpegArchiveIdentity
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    $resolvedZip = Resolve-FfmpegVendorLocalZipInput -ZipPath $ZipPath
    Assert-FfmpegVendorFileHash -Path $resolvedZip -Length $Lock.archive.length -Sha256 $Lock.archive.sha256 -Context 'Approved vendor ZIP'
    return $resolvedZip
}

function Assert-FfmpegArchiveStructure
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $ZipPath,
        [Parameter(Mandatory = $true)]
        [object] $Lock
    )

    Assert-FfmpegVendorZip -ZipPath $ZipPath -Lock $Lock
}

function Get-FfmpegPeMetadata
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    return Read-FfmpegVendorPeMetadata -Bytes $Bytes -Context $Context
}

function Assert-FfmpegLibraryMetadata
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Library,
        [Parameter(Mandatory = $true)]
        [object] $Metadata,
        [Parameter(Mandatory = $true)]
        [string[]] $VendoredNames
    )

    Assert-FfmpegVendorPeMatches -Library $Library -Metadata $Metadata -VendoredNames $VendoredNames
}

function Write-FfmpegUtf8Lf
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Text,
        [Parameter(Mandatory = $true)]
        [string] $BoundaryRoot
    )

    Write-FfmpegVendorUtf8File -Path $Path -Text $Text -BoundaryRoot $BoundaryRoot
}

if ($MyInvocation.InvocationName -cne '.')
{
    Invoke-FfmpegVendorVerification -RunSelfTest:$SelfTest
}
