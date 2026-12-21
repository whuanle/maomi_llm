[CmdletBinding(PositionalBinding = $false)]
param(
    [string] $ArchivePath,
    [string] $RepositoryRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-LinuxFfmpegCondition
{
    param(
        [Parameter(Mandatory = $true)]
        [bool] $Condition,
        [Parameter(Mandatory = $true)]
        [string] $Message
    )

    if (-not $Condition)
    {
        throw "Linux FFmpeg vendor verification failed: $Message"
    }
}

function Assert-LinuxFfmpegHash
{
    param(
        [AllowNull()]
        [object] $Value,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-LinuxFfmpegCondition ($Value -is [string] -and [string] $Value -cmatch '^[0-9A-F]{64}$') "$Context must be an uppercase SHA-256 string."
}

function Assert-LinuxFfmpegSafeRelativePath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    Assert-LinuxFfmpegCondition (-not [string]::IsNullOrWhiteSpace($Path)) "$Context cannot be empty."
    Assert-LinuxFfmpegCondition (-not $Path.Contains('\')) "$Context must use forward slashes."
    Assert-LinuxFfmpegCondition (-not $Path.StartsWith('/')) "$Context must be relative."
    Assert-LinuxFfmpegCondition (-not $Path.Contains(':')) "$Context cannot contain a drive or URI scheme."
    Assert-LinuxFfmpegCondition (-not $Path.Contains('//')) "$Context cannot contain empty path segments."
    Assert-LinuxFfmpegCondition ($Path.IndexOfAny([char[]] @('*', '?', '[', ']')) -lt 0) "$Context cannot contain wildcard syntax."

    $pathToCheck = $Path.TrimEnd('/')
    foreach ($segment in $pathToCheck.Split('/'))
    {
        Assert-LinuxFfmpegCondition ($segment -cnotin @('', '.', '..')) "$Context contains an unsafe segment."
    }
}

function Get-LinuxFfmpegSha256
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes
    )

    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Bytes))
}

function Assert-LinuxFfmpegFile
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

    Assert-LinuxFfmpegCondition ($Bytes.LongLength -eq $Length) "$Context has length $($Bytes.LongLength), expected $Length."
    $actualHash = Get-LinuxFfmpegSha256 -Bytes $Bytes
    Assert-LinuxFfmpegCondition ($actualHash -ceq $Sha256) "$Context has SHA-256 $actualHash, expected $Sha256."
}

function Assert-LinuxFfmpegNoReparsePoint
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    $item = Get-Item -LiteralPath $Path -Force
    while ($null -ne $item)
    {
        Assert-LinuxFfmpegCondition (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0) "Reparse point is not allowed at '$($item.FullName)'."
        if ($null -ne $item.PSObject.Properties['LinkType'] -and -not [string]::IsNullOrWhiteSpace([string] $item.LinkType))
        {
            throw "Linux FFmpeg vendor verification failed: link is not allowed at '$($item.FullName)'."
        }

        $parent = [IO.Path]::GetDirectoryName($item.FullName)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $item.FullName)
        {
            break
        }
        $item = Get-Item -LiteralPath $parent -Force
    }
}

function Resolve-LinuxFfmpegRepositoryPath
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Root,
        [Parameter(Mandatory = $true)]
        [string] $RelativePath,
        [switch] $File,
        [switch] $Directory
    )

    Assert-LinuxFfmpegSafeRelativePath -Path $RelativePath -Context 'Repository path'
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\', '/')
    $full = [IO.Path]::GetFullPath([IO.Path]::Combine($rootFull, $RelativePath.Replace('/', [IO.Path]::DirectorySeparatorChar)))
    $prefix = $rootFull + [IO.Path]::DirectorySeparatorChar
    Assert-LinuxFfmpegCondition ($full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) "Repository path escapes its root: '$RelativePath'."
    if ($File)
    {
        Assert-LinuxFfmpegCondition ([IO.File]::Exists($full)) "Required file is missing: '$RelativePath'."
    }
    if ($Directory)
    {
        Assert-LinuxFfmpegCondition ([IO.Directory]::Exists($full)) "Required directory is missing: '$RelativePath'."
    }
    Assert-LinuxFfmpegNoReparsePoint -Path $full
    return $full
}

function Assert-LinuxFfmpegJsonUniqueKeys
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Text,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    function Visit-LinuxFfmpegJsonElement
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
                Assert-LinuxFfmpegCondition ($seen.Add($property.Name)) "$Path has duplicate JSON property '$($property.Name)'."
                Visit-LinuxFfmpegJsonElement -Element $property.Value -Path "$Path.$($property.Name)"
            }
        }
        elseif ($Element.ValueKind -eq [Text.Json.JsonValueKind]::Array)
        {
            $index = 0
            foreach ($item in $Element.EnumerateArray())
            {
                Visit-LinuxFfmpegJsonElement -Element $item -Path "$Path[$index]"
                $index++
            }
        }
    }

    $document = [Text.Json.JsonDocument]::Parse($Text)
    try
    {
        Visit-LinuxFfmpegJsonElement -Element $document.RootElement -Path '$'
    }
    finally
    {
        $document.Dispose()
    }
}

function Read-LinuxFfmpegJsonFile
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    [byte[]] $bytes = [IO.File]::ReadAllBytes($Path)
    Assert-LinuxFfmpegCondition (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) "$Context cannot have a UTF-8 BOM."
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($bytes)
    Assert-LinuxFfmpegJsonUniqueKeys -Text $text -Context $Context
    return $text | ConvertFrom-Json
}

function Assert-LinuxFfmpegExactSequence
{
    param(
        [object] $Actual,
        [object] $Expected,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    [string[]] $actualValues = @($Actual)
    [string[]] $expectedValues = @($Expected)
    Assert-LinuxFfmpegCondition ($actualValues.Length -eq $expectedValues.Length) "$Context has a different count."
    for ($index = 0; $index -lt $expectedValues.Length; $index++)
    {
        Assert-LinuxFfmpegCondition ($actualValues[$index] -ceq $expectedValues[$index]) "$Context differs at index ${index}: actual '$($actualValues[$index])', expected '$($expectedValues[$index])'."
    }
}

function Read-LinuxFfmpegCanonicalLines
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [ValidateSet('LF', 'CRLF')]
        [string] $LineEnding,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    [byte[]] $bytes = [IO.File]::ReadAllBytes($Path)
    Assert-LinuxFfmpegCondition (-not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)) "$Context cannot have a UTF-8 BOM."
    $text = [Text.UTF8Encoding]::new($false, $true).GetString($bytes)
    if ($LineEnding -ceq 'LF')
    {
        Assert-LinuxFfmpegCondition (-not $text.Contains("`r")) "$Context must use LF line endings."
        Assert-LinuxFfmpegCondition ($text.EndsWith("`n")) "$Context must end with LF."
        return $text.Substring(0, $text.Length - 1).Split("`n")
    }

    Assert-LinuxFfmpegCondition ($text.EndsWith("`r`n")) "$Context must end with CRLF."
    $withoutFinal = $text.Substring(0, $text.Length - 2)
    Assert-LinuxFfmpegCondition (-not $withoutFinal.Replace("`r`n", '').Contains("`n") -and -not $withoutFinal.Replace("`r`n", '').Contains("`r")) "$Context must use CRLF line endings."
    return [regex]::Split($withoutFinal, "`r`n")
}

function Assert-LinuxFfmpegExactDirectoryEntries
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string[]] $ExpectedNames,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    [string[]] $actual = @(Get-ChildItem -LiteralPath $Path -Force | ForEach-Object Name | Sort-Object)
    [string[]] $expected = @($ExpectedNames | Sort-Object)
    Assert-LinuxFfmpegExactSequence -Actual $actual -Expected $expected -Context $Context
    foreach ($item in Get-ChildItem -LiteralPath $Path -Force)
    {
        Assert-LinuxFfmpegNoReparsePoint -Path $item.FullName
    }
}

function Read-LinuxFfmpegUInt16
{
    param([byte[]] $Bytes, [long] $Offset, [string] $Context)
    Assert-LinuxFfmpegCondition ($Offset -ge 0 -and $Offset + 2 -le $Bytes.LongLength) "$Context is out of bounds."
    return [uint16] ([uint16] $Bytes[$Offset] -bor ([uint16] $Bytes[$Offset + 1] -shl 8))
}

function Read-LinuxFfmpegUInt32
{
    param([byte[]] $Bytes, [long] $Offset, [string] $Context)
    Assert-LinuxFfmpegCondition ($Offset -ge 0 -and $Offset + 4 -le $Bytes.LongLength) "$Context is out of bounds."
    return [uint32] ([uint32] $Bytes[$Offset] -bor ([uint32] $Bytes[$Offset + 1] -shl 8) -bor ([uint32] $Bytes[$Offset + 2] -shl 16) -bor ([uint32] $Bytes[$Offset + 3] -shl 24))
}

function Read-LinuxFfmpegUInt64
{
    param([byte[]] $Bytes, [long] $Offset, [string] $Context)
    $low = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset $Offset -Context $Context
    $high = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset ($Offset + 4) -Context $Context
    return [uint64] $low -bor ([uint64] $high -shl 32)
}

function Read-LinuxFfmpegInt64
{
    param([byte[]] $Bytes, [long] $Offset, [string] $Context)
    return [BitConverter]::ToInt64($Bytes, [int] $Offset)
}

function Read-LinuxFfmpegAscii
{
    param([byte[]] $Bytes, [long] $Offset, [long] $Limit, [string] $Context)
    Assert-LinuxFfmpegCondition ($Offset -ge 0 -and $Offset -lt $Bytes.LongLength -and $Offset -lt $Limit -and $Limit -le $Bytes.LongLength) "$Context is out of bounds."
    $length = 0
    while ($Offset + $length -lt $Limit -and $Bytes[$Offset + $length] -ne 0 -and $length -lt 4096)
    {
        $length++
    }
    Assert-LinuxFfmpegCondition ($length -lt 4096 -and $Offset + $length -lt $Limit) "$Context is not NUL-terminated."
    return [Text.Encoding]::ASCII.GetString($Bytes, [int] $Offset, $length)
}

function Convert-LinuxFfmpegVirtualAddressToOffset
{
    param(
        [byte[]] $Bytes,
        [object[]] $Programs,
        [uint64] $Address,
        [uint64] $Length,
        [string] $Context
    )

    foreach ($program in $Programs)
    {
        if ($program.Type -ne 1 -or $Address -lt $program.VirtualAddress)
        {
            continue
        }
        [uint64] $delta = $Address - $program.VirtualAddress
        if ($delta -gt [uint64] $program.FileSize -or $Length -gt ([uint64] $program.FileSize - $delta))
        {
            continue
        }
        [long] $offset = $program.Offset + [long] $delta
        Assert-LinuxFfmpegCondition ($offset -ge 0 -and $offset + [long] $Length -le $Bytes.LongLength) "$Context is outside a PT_LOAD segment."
        return $offset
    }

    throw "Linux FFmpeg vendor verification failed: $Context does not map through a PT_LOAD segment."
}

function Get-LinuxFfmpegElfTypeName
{
    param([int] $Type)
    switch ($Type)
    {
        0 { return 'NOTYPE' }
        1 { return 'OBJECT' }
        2 { return 'FUNC' }
        3 { return 'SECTION' }
        4 { return 'FILE' }
        5 { return 'COMMON' }
        6 { return 'TLS' }
        10 { return 'IFUNC' }
        default { return "TYPE$Type" }
    }
}

function Get-LinuxFfmpegElfVisibilityName
{
    param([int] $Visibility)
    switch ($Visibility)
    {
        0 { return 'DEFAULT' }
        1 { return 'INTERNAL' }
        2 { return 'HIDDEN' }
        3 { return 'PROTECTED' }
        default { return "VIS$Visibility" }
    }
}

function Get-LinuxFfmpegElfSectionIndexName
{
    param([int] $Index)
    switch ($Index)
    {
        0xFFF1 { return 'ABS' }
        0xFFF2 { return 'COM' }
        default { return [string] $Index }
    }
}

function Read-LinuxFfmpegElf
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [string] $FileName
    )

    Assert-LinuxFfmpegCondition ($Bytes.LongLength -ge 64 -and $Bytes[0] -eq 0x7F -and $Bytes[1] -eq [byte] [char] 'E' -and $Bytes[2] -eq [byte] [char] 'L' -and $Bytes[3] -eq [byte] [char] 'F') "$FileName has no ELF header."
    Assert-LinuxFfmpegCondition ($Bytes[4] -eq 2 -and $Bytes[5] -eq 1 -and $Bytes[6] -eq 1) "$FileName is not ELF64 little-endian version 1."
    Assert-LinuxFfmpegCondition ((Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 16 -Context "$FileName e_type") -eq 3) "$FileName is not ET_DYN."
    Assert-LinuxFfmpegCondition ((Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 18 -Context "$FileName e_machine") -eq 62) "$FileName is not EM_X86_64."
    Assert-LinuxFfmpegCondition ((Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 52 -Context "$FileName e_ehsize") -eq 64) "$FileName has an unexpected ELF header size."

    [long] $programOffset = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset 32 -Context "$FileName e_phoff")
    [int] $programEntrySize = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 54 -Context "$FileName e_phentsize"
    [int] $programCount = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 56 -Context "$FileName e_phnum"
    [long] $sectionOffset = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset 40 -Context "$FileName e_shoff")
    [int] $sectionEntrySize = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 58 -Context "$FileName e_shentsize"
    [int] $sectionCount = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset 60 -Context "$FileName e_shnum"
    Assert-LinuxFfmpegCondition ($programEntrySize -eq 56 -and $programCount -gt 0 -and $programOffset + ($programCount * 56L) -le $Bytes.LongLength) "$FileName has invalid program headers."
    Assert-LinuxFfmpegCondition ($sectionEntrySize -eq 64 -and $sectionCount -gt 0 -and $sectionOffset + ($sectionCount * 64L) -le $Bytes.LongLength) "$FileName has invalid section headers."

    $programs = [Collections.Generic.List[object]]::new()
    for ($index = 0; $index -lt $programCount; $index++)
    {
        [long] $offset = $programOffset + ($index * 56L)
        $programs.Add([pscustomobject] @{
            Type = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset $offset -Context "$FileName p_type"
            Offset = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 8) -Context "$FileName p_offset")
            VirtualAddress = Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 16) -Context "$FileName p_vaddr"
            FileSize = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 32) -Context "$FileName p_filesz")
            MemorySize = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 40) -Context "$FileName p_memsz")
        })
    }

    $sections = [Collections.Generic.List[object]]::new()
    for ($index = 0; $index -lt $sectionCount; $index++)
    {
        [long] $offset = $sectionOffset + ($index * 64L)
        $sections.Add([pscustomobject] @{
            Index = $index
            Type = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset ($offset + 4) -Context "$FileName sh_type"
            Offset = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 24) -Context "$FileName sh_offset")
            Size = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 32) -Context "$FileName sh_size")
            Link = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset ($offset + 40) -Context "$FileName sh_link"
            EntrySize = [long] (Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 56) -Context "$FileName sh_entsize")
        })
    }

    [object[]] $dynamicPrograms = @($programs | Where-Object Type -eq 2)
    Assert-LinuxFfmpegCondition ($dynamicPrograms.Count -eq 1) "$FileName must have one PT_DYNAMIC segment."
    $dynamic = $dynamicPrograms[0]
    Assert-LinuxFfmpegCondition ($dynamic.Offset -ge 0 -and $dynamic.Offset + $dynamic.FileSize -le $Bytes.LongLength) "$FileName has an invalid PT_DYNAMIC range."

    [uint64] $stringAddress = 0
    [uint64] $stringSize = 0
    [uint64] $symbolEntrySize = 0
    [uint64] $sonameOffset = 0
    $neededOffsets = [Collections.Generic.List[uint64]]::new()
    $dynamicTerminated = $false
    for ($offset = $dynamic.Offset; $offset + 16 -le $dynamic.Offset + $dynamic.FileSize; $offset += 16)
    {
        [long] $tag = Read-LinuxFfmpegInt64 -Bytes $Bytes -Offset $offset -Context "$FileName dynamic tag"
        [uint64] $value = Read-LinuxFfmpegUInt64 -Bytes $Bytes -Offset ($offset + 8) -Context "$FileName dynamic value"
        if ($tag -eq 0)
        {
            $dynamicTerminated = $true
            break
        }
        switch ($tag)
        {
            1 { $neededOffsets.Add($value) }
            5 { $stringAddress = $value }
            10 { $stringSize = $value }
            11 { $symbolEntrySize = $value }
            14 { $sonameOffset = $value }
            15 { throw "Linux FFmpeg vendor verification failed: $FileName contains DT_RPATH." }
            29 { throw "Linux FFmpeg vendor verification failed: $FileName contains DT_RUNPATH." }
        }
    }

    Assert-LinuxFfmpegCondition ($dynamicTerminated) "$FileName PT_DYNAMIC has no terminator."
    Assert-LinuxFfmpegCondition ($stringAddress -ne 0 -and $stringSize -gt 0 -and $stringSize -le [uint64] [int]::MaxValue -and $symbolEntrySize -eq 24) "$FileName has invalid dynamic metadata."
    Assert-LinuxFfmpegCondition ($sonameOffset -lt $stringSize) "$FileName has an invalid SONAME string offset."
    foreach ($neededOffset in $neededOffsets)
    {
        Assert-LinuxFfmpegCondition ($neededOffset -lt $stringSize) "$FileName has an invalid DT_NEEDED string offset."
    }
    [long] $stringOffset = Convert-LinuxFfmpegVirtualAddressToOffset -Bytes $Bytes -Programs @($programs) -Address $stringAddress -Length $stringSize -Context "$FileName DT_STRTAB"
    $soname = Read-LinuxFfmpegAscii -Bytes $Bytes -Offset ($stringOffset + [long] $sonameOffset) -Limit ($stringOffset + [long] $stringSize) -Context "$FileName SONAME"
    $needed = @($neededOffsets | ForEach-Object { Read-LinuxFfmpegAscii -Bytes $Bytes -Offset ($stringOffset + [long] $_) -Limit ($stringOffset + [long] $stringSize) -Context "$FileName DT_NEEDED" })

    [object[]] $dynamicSymbols = @($sections | Where-Object Type -eq 11)
    Assert-LinuxFfmpegCondition ($dynamicSymbols.Count -eq 1) "$FileName must have one SHT_DYNSYM section."
    $symbols = $dynamicSymbols[0]
    Assert-LinuxFfmpegCondition ($symbols.EntrySize -eq 24 -and $symbols.Size % 24 -eq 0 -and $symbols.Link -lt $sections.Count) "$FileName has invalid dynamic symbol metadata."
    $symbolStrings = $sections[[int] $symbols.Link]
    Assert-LinuxFfmpegCondition ($symbolStrings.Type -eq 3 -and $symbolStrings.Offset -ge 0 -and $symbolStrings.Offset + $symbolStrings.Size -le $Bytes.LongLength) "$FileName has invalid dynamic symbol strings."
    [object[]] $versionTables = @($sections | Where-Object { $_.Type -eq 0x6FFFFFFF -and $_.Link -eq $symbols.Index })
    Assert-LinuxFfmpegCondition ($versionTables.Count -eq 1 -and $versionTables[0].EntrySize -eq 2 -and $versionTables[0].Size -eq (($symbols.Size / 24) * 2)) "$FileName has invalid GNU version metadata."
    $versions = $versionTables[0]
    [object[]] $versionDefinitions = @($sections | Where-Object { $_.Type -eq 0x6FFFFFFD -and $_.Link -eq $symbols.Link })
    Assert-LinuxFfmpegCondition ($versionDefinitions.Count -eq 1) "$FileName must have one GNU version definition section."
    $versionDefinition = $versionDefinitions[0]

    $versionNames = [Collections.Generic.Dictionary[int, string]]::new()
    [long] $versionCursor = $versionDefinition.Offset
    [long] $versionEnd = $versionDefinition.Offset + $versionDefinition.Size
    while ($versionCursor -lt $versionEnd)
    {
        Assert-LinuxFfmpegCondition ($versionCursor + 20 -le $versionEnd) "$FileName has a truncated GNU version definition."
        [int] $definitionIndex = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset ($versionCursor + 4) -Context "$FileName vd_ndx"
        [int] $auxCount = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset ($versionCursor + 6) -Context "$FileName vd_cnt"
        [uint32] $auxRelative = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset ($versionCursor + 12) -Context "$FileName vd_aux"
        [uint32] $nextRelative = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset ($versionCursor + 16) -Context "$FileName vd_next"
        Assert-LinuxFfmpegCondition ($auxCount -gt 0 -and $auxRelative -ge 20) "$FileName has an invalid GNU version definition."
        [long] $auxOffset = $versionCursor + $auxRelative
        Assert-LinuxFfmpegCondition ($auxOffset + 8 -le $versionEnd) "$FileName has a truncated GNU version auxiliary record."
        [uint32] $versionNameOffset = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset $auxOffset -Context "$FileName vda_name"
        Assert-LinuxFfmpegCondition ($versionNameOffset -lt $symbolStrings.Size) "$FileName has an invalid GNU version name offset."
        $versionNames[$definitionIndex] = Read-LinuxFfmpegAscii -Bytes $Bytes -Offset ($symbolStrings.Offset + [long] $versionNameOffset) -Limit ($symbolStrings.Offset + $symbolStrings.Size) -Context "$FileName GNU version name"
        if ($nextRelative -eq 0)
        {
            $versionCursor = $versionEnd
        }
        else
        {
            Assert-LinuxFfmpegCondition ($nextRelative -ge 20) "$FileName has an invalid GNU version chain."
            $versionCursor += $nextRelative
        }
    }

    $rows = [Collections.Generic.List[string]]::new()
    [int] $functionCount = 0
    [int] $objectCount = 0
    $exportNames = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    [long] $symbolOffset = $symbols.Offset
    [int] $symbolIndex = 0
    while ($symbolOffset -lt $symbols.Offset + $symbols.Size)
    {
        [uint32] $nameOffset = Read-LinuxFfmpegUInt32 -Bytes $Bytes -Offset $symbolOffset -Context "$FileName st_name"
        [int] $info = $Bytes[$symbolOffset + 4]
        [int] $visibility = $Bytes[$symbolOffset + 5] -band 3
        [int] $sectionIndex = Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset ($symbolOffset + 6) -Context "$FileName st_shndx"
        [int] $binding = $info -shr 4
        [int] $type = $info -band 15
        if ($nameOffset -eq 0 -or $sectionIndex -eq 0 -or ($binding -ne 1 -and $binding -ne 2))
        {
            $symbolOffset += 24
            $symbolIndex++
            continue
        }
        Assert-LinuxFfmpegCondition ($nameOffset -lt $symbolStrings.Size) "$FileName has an invalid dynamic symbol name offset."
        $name = Read-LinuxFfmpegAscii -Bytes $Bytes -Offset ($symbolStrings.Offset + [long] $nameOffset) -Limit ($symbolStrings.Offset + $symbolStrings.Size) -Context "$FileName dynamic symbol name"
        [int] $versionIndex = (Read-LinuxFfmpegUInt16 -Bytes $Bytes -Offset ($versions.Offset + ($symbolIndex * 2)) -Context "$FileName GNU symbol version") -band 0x7FFF
        $version = ''
        if ($versionIndex -gt 1)
        {
            Assert-LinuxFfmpegCondition ($versionNames.ContainsKey($versionIndex)) "$FileName has no definition for symbol version $versionIndex."
            $version = $versionNames[$versionIndex]
        }
        if ($versionIndex -eq 0)
        {
            continue
        }

        $bindName = if ($binding -eq 1) { 'GLOBAL' } else { 'WEAK' }
        $typeName = Get-LinuxFfmpegElfTypeName -Type $type
        $visibilityName = Get-LinuxFfmpegElfVisibilityName -Visibility $visibility
        $indexName = Get-LinuxFfmpegElfSectionIndexName -Index $sectionIndex
        if ($indexName -ceq 'ABS')
        {
            $version = ''
        }
        $rows.Add("$FileName`t$name`t$version`t$typeName`t$bindName`t$visibilityName`t$indexName")
        [void] $exportNames.Add($name)
        if ($type -eq 2)
        {
            $functionCount++
        }
        elseif ($type -eq 1)
        {
            $objectCount++
        }
        $symbolOffset += 24
        $symbolIndex++
    }

    [string[]] $sortedRows = @($rows)
    [Array]::Sort($sortedRows, [StringComparer]::Ordinal)
    return [pscustomobject] @{
        Soname = $soname
        Needed = [string[]] $needed
        Rows = $sortedRows
        FunctionCount = $functionCount
        ObjectCount = $objectCount
        ExportNames = $exportNames
    }
}

function Get-LinuxFfmpegAsciiOccurrenceCount
{
    param(
        [Parameter(Mandatory = $true)]
        [byte[]] $Bytes,
        [Parameter(Mandatory = $true)]
        [byte[]] $Pattern
    )

    $count = 0
    for ($offset = 0; $offset + $Pattern.Length -le $Bytes.Length; $offset++)
    {
        if ($Bytes[$offset] -ne $Pattern[0])
        {
            continue
        }
        $matches = $true
        for ($patternOffset = 1; $patternOffset -lt $Pattern.Length; $patternOffset++)
        {
            if ($Bytes[$offset + $patternOffset] -ne $Pattern[$patternOffset])
            {
                $matches = $false
                break
            }
        }
        if ($matches)
        {
            $count++
            $offset += $Pattern.Length - 1
        }
    }
    return $count
}

function Invoke-LinuxFfmpegTarCapture
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Tar,
        [Parameter(Mandatory = $true)]
        [string[]] $Arguments,
        [Parameter(Mandatory = $true)]
        [string] $Context
    )

    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Tar
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    foreach ($argument in $Arguments)
    {
        [void] $startInfo.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    [void] $process.Start()
    $standardOutput = $process.StandardOutput.ReadToEnd()
    $standardError = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    Assert-LinuxFfmpegCondition ($process.ExitCode -eq 0) "$Context failed with exit code $($process.ExitCode): $standardError"
    return $standardOutput
}

function Export-LinuxFfmpegTarMember
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Tar,
        [Parameter(Mandatory = $true)]
        [string] $Archive,
        [Parameter(Mandatory = $true)]
        [string] $Member,
        [Parameter(Mandatory = $true)]
        [string] $Destination
    )

    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Tar
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    foreach ($argument in @('-xOf', $Archive, '--', $Member))
    {
        [void] $startInfo.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    [void] $process.Start()
    $errorTask = $process.StandardError.ReadToEndAsync()
    $output = [IO.File]::Open($Destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try
    {
        $process.StandardOutput.BaseStream.CopyTo($output)
    }
    finally
    {
        $output.Dispose()
    }
    $standardError = $errorTask.GetAwaiter().GetResult()
    $process.WaitForExit()
    Assert-LinuxFfmpegCondition ($process.ExitCode -eq 0) "Archive member extraction failed for '$Member' with exit code $($process.ExitCode): $standardError"
}

function Assert-LinuxFfmpegLock
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $Root
    )

    Assert-LinuxFfmpegCondition ($Lock.schemaVersion -eq 1) 'Unsupported Linux vendor lock schema version.'
    Assert-LinuxFfmpegCondition ($Lock.profile -ceq 'maomi-ffmpeg-linux-x64-lgpl-v1') 'Unexpected Linux vendor profile.'
    Assert-LinuxFfmpegCondition ($Lock.archive.format -ceq 'tar.xz') 'Linux vendor archive format changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.fileName -ceq 'ffmpeg-n7.1.1-5-g276bd388f3-linux64-lgpl-shared-7.1.tar.xz') 'Approved Linux archive filename changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.length -eq 47163840) 'Approved Linux archive length changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.sha256 -ceq '2D3E7E1C5E960EE9424037F4A94BB17E3B1BAEAE5B948F8C1991B66C0843398D') 'Approved Linux archive SHA-256 changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.rootEntry -ceq 'ffmpeg-n7.1.1-5-g276bd388f3-linux64-lgpl-shared-7.1') 'Approved Linux archive root changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.origin.publisher -ceq 'FFmpeg-Builds (BtbN)') 'Approved Linux archive publisher changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.entryAllowlist.entryCount -eq 242) 'Linux archive entry count changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.symlinks.Count -eq 14) 'Linux archive symlink count changed.'
    Assert-LinuxFfmpegCondition ($Lock.archive.admittedFiles.Count -eq 6) 'Linux admitted archive object count changed.'
    Assert-LinuxFfmpegCondition ($Lock.identity.ffmpegVersion -ceq '7.1.1' -and $Lock.identity.buildIdentity -ceq 'n7.1.1-5-g276bd388f3-20250331') 'Linux FFmpeg build identity changed.'
    Assert-LinuxFfmpegCondition ($Lock.identity.sourceRevision -ceq '276bd388f33b5071799691aee6e0cd99c7133d61') 'Linux FFmpeg source revision changed.'
    Assert-LinuxFfmpegCondition ($Lock.identity.architecture -ceq 'linux-x64' -and $Lock.identity.linkage -ceq 'shared' -and $Lock.identity.spdxLicense -ceq 'LGPL-3.0-or-later') 'Linux FFmpeg identity changed.'
    Assert-LinuxFfmpegCondition ($Lock.dynamicExportAllowlist.lineCount -eq 984 -and $Lock.dynamicExportAllowlist.length -eq 72927) 'Linux dynamic export allowlist dimensions changed.'
    Assert-LinuxFfmpegCondition ($Lock.dynamicExportAllowlist.sha256 -ceq 'E616D3F3F26B5DBF48E424DB8CEE2FB91C2B84932E79E350BBABCA9E3A214185') 'Linux dynamic export allowlist SHA-256 changed.'
    Assert-LinuxFfmpegCondition ($Lock.legal.sourceOffer.packagePath -ceq 'notices/FFMPEG-LINUX-SOURCE-OFFER.md') 'Linux source-offer package path changed.'

    [string[]] $expectedLibraries = @('libavformat.so.61', 'libavcodec.so.61', 'libavutil.so.59', 'libswscale.so.8', 'libswresample.so.5')
    Assert-LinuxFfmpegExactSequence -Actual @($Lock.libraries | ForEach-Object fileName) -Expected $expectedLibraries -Context 'Linux library order'
    foreach ($record in @($Lock.archive.admittedFiles) + @($Lock.archive.symlinks))
    {
        $pathProperty = if ($null -ne $record.PSObject.Properties['archivePath']) { 'archivePath' } else { 'path' }
        Assert-LinuxFfmpegSafeRelativePath -Path ([string] $record.$pathProperty) -Context "Linux archive record $pathProperty"
    }
}

function Assert-LinuxFfmpegArchive
{
    param(
        [Parameter(Mandatory = $true)]
        [string] $Archive,
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string[]] $ExpectedEntries,
        [Parameter(Mandatory = $true)]
        [string] $Root
    )

    Assert-LinuxFfmpegNoReparsePoint -Path $Archive
    [byte[]] $archiveBytes = [IO.File]::ReadAllBytes($Archive)
    Assert-LinuxFfmpegFile -Bytes $archiveBytes -Length $Lock.archive.length -Sha256 $Lock.archive.sha256 -Context 'Approved Linux vendor archive'

    $tarCommand = Get-Command tar -ErrorAction Stop
    $tar = $tarCommand.Source
    $nameOutput = Invoke-LinuxFfmpegTarCapture -Tar $tar -Arguments @('-tf', $Archive) -Context 'tar entry listing'
    [string[]] $names = @([regex]::Split($nameOutput, "`r?`n") | Where-Object { $_.Length -gt 0 })
    [string[]] $sortedNames = @($names)
    [string[]] $sortedExpectedEntries = @($ExpectedEntries)
    [Array]::Sort($sortedNames, [StringComparer]::Ordinal)
    [Array]::Sort($sortedExpectedEntries, [StringComparer]::Ordinal)
    Assert-LinuxFfmpegExactSequence -Actual $sortedNames -Expected $sortedExpectedEntries -Context 'Linux archive entry set'

    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $seenFolded = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in $names)
    {
        $isDirectory = $name.EndsWith('/')
        Assert-LinuxFfmpegSafeRelativePath -Path ($name.TrimEnd('/')) -Context "Archive member '$name'"
        Assert-LinuxFfmpegCondition ($seen.Add($name)) "Archive has duplicate member '$name'."
        Assert-LinuxFfmpegCondition ($seenFolded.Add($name)) "Archive has case-alias member '$name'."
        Assert-LinuxFfmpegCondition ($name.StartsWith($Lock.archive.rootEntry + '/', [StringComparison]::Ordinal) -or $name.TrimEnd('/') -ceq $Lock.archive.rootEntry) "Archive member escapes approved root: '$name'."
    }

    $symlinkTargets = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
    foreach ($symlink in $Lock.archive.symlinks)
    {
        Assert-LinuxFfmpegCondition (-not $symlinkTargets.ContainsKey([string] $symlink.path)) "Locked symlink path is duplicated: '$($symlink.path)'."
        Assert-LinuxFfmpegSafeRelativePath -Path $symlink.target -Context "Symlink target for '$($symlink.path)'"
        $symlinkTargets.Add([string] $symlink.path, [string] $symlink.target)
    }

    $verboseOutput = Invoke-LinuxFfmpegTarCapture -Tar $tar -Arguments @('-tvf', $Archive) -Context 'tar verbose listing'
    [string[]] $verbose = @([regex]::Split($verboseOutput, "`r?`n") | Where-Object { $_.Length -gt 0 })
    Assert-LinuxFfmpegCondition ($verbose.Count -eq $names.Count) 'Verbose archive listing count differs from the name listing.'
    for ($index = 0; $index -lt $names.Count; $index++)
    {
        $name = $names[$index]
        $line = $verbose[$index]
        $type = $line[0]
        if ($name.EndsWith('/'))
        {
            Assert-LinuxFfmpegCondition ($type -ceq 'd' -and $line.EndsWith(' ' + $name, [StringComparison]::Ordinal)) "Archive directory metadata changed for '$name'."
        }
        elseif ($symlinkTargets.ContainsKey($name))
        {
            $suffix = ' ' + $name + ' -> ' + $symlinkTargets[$name]
            Assert-LinuxFfmpegCondition ($type -ceq 'l' -and $line.EndsWith($suffix, [StringComparison]::Ordinal)) "Archive symlink or target changed for '$name'."
        }
        else
        {
            Assert-LinuxFfmpegCondition ($type -ceq '-' -and $line.EndsWith(' ' + $name, [StringComparison]::Ordinal)) "Archive member '$name' is not the expected regular file."
        }
    }

    $observedSymlinks = [Collections.Generic.List[string]]::new()
    for ($index = 0; $index -lt $names.Count; $index++)
    {
        if ($verbose[$index][0] -ceq 'l')
        {
            $observedSymlinks.Add($names[$index])
        }
    }
    [string[]] $expectedSymlinkNames = @($Lock.archive.symlinks | ForEach-Object path | Sort-Object)
    [string[]] $actualSymlinkNames = @($observedSymlinks | Sort-Object)
    Assert-LinuxFfmpegExactSequence -Actual $actualSymlinkNames -Expected $expectedSymlinkNames -Context 'Linux archive symlink path list'

    $temporaryRoot = Join-Path ([IO.Path]::GetTempPath()) ('maomi-ffmpeg-linux-verify-' + [Guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($temporaryRoot) | Out-Null
    try
    {
        $memberIndex = 0
        foreach ($admitted in $Lock.archive.admittedFiles)
        {
            Assert-LinuxFfmpegCondition ($seen.Contains([string] $admitted.archivePath)) "Admitted member is absent from the archive: '$($admitted.archivePath)'."
            $destination = Join-Path $temporaryRoot ("member-$memberIndex.bin")
            Export-LinuxFfmpegTarMember -Tar $tar -Archive $Archive -Member $admitted.archivePath -Destination $destination
            [byte[]] $memberBytes = [IO.File]::ReadAllBytes($destination)
            Assert-LinuxFfmpegFile -Bytes $memberBytes -Length $admitted.length -Sha256 $admitted.sha256 -Context "Admitted archive member '$($admitted.archivePath)'"
            if ($admitted.kind -ceq 'shared-library')
            {
                $symlinkPath = [string] $admitted.archiveSonamePath
                Assert-LinuxFfmpegCondition ($symlinkTargets.ContainsKey($symlinkPath) -and $symlinkTargets[$symlinkPath] -ceq $admitted.archiveSonameTarget) "Admitted SONAME symlink changed for '$($admitted.archivePath)'."
            }
            $memberIndex++
        }
    }
    finally
    {
        Remove-Item -LiteralPath $temporaryRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Assert-LinuxFfmpegPayload
{
    param(
        [Parameter(Mandatory = $true)]
        [object] $Lock,
        [Parameter(Mandatory = $true)]
        [string] $Root
    )

    $projectPath = 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg'
    $projectRoot = Resolve-LinuxFfmpegRepositoryPath -Root $Root -RelativePath $projectPath -Directory
    $payloadRoot = Resolve-LinuxFfmpegRepositoryPath -Root $projectRoot -RelativePath 'runtimes/linux-x64/native' -Directory
    Assert-LinuxFfmpegExactDirectoryEntries -Path $payloadRoot -ExpectedNames @(@($Lock.libraries | ForEach-Object fileName) + 'FFMPEG-VENDOR-MANIFEST.json') -Context 'Linux native payload directory'

    $exportPath = Resolve-LinuxFfmpegRepositoryPath -Root $Root -RelativePath $Lock.dynamicExportAllowlist.path -File
    [byte[]] $exportBytes = [IO.File]::ReadAllBytes($exportPath)
    Assert-LinuxFfmpegFile -Bytes $exportBytes -Length $Lock.dynamicExportAllowlist.length -Sha256 $Lock.dynamicExportAllowlist.sha256 -Context 'Linux dynamic export allowlist'
    [string[]] $lockedRows = Read-LinuxFfmpegCanonicalLines -Path $exportPath -LineEnding CRLF -Context 'Linux dynamic export allowlist'
    Assert-LinuxFfmpegCondition ($lockedRows.Count -eq $Lock.dynamicExportAllowlist.lineCount) 'Linux dynamic export allowlist line count changed.'
    $uniqueLockedRows = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($row in $lockedRows)
    {
        Assert-LinuxFfmpegCondition ($uniqueLockedRows.Add($row)) 'Linux dynamic export allowlist contains a duplicate row.'
    }

    $allActualRows = [Collections.Generic.List[string]]::new()
    $libraryBytes = @{}
    foreach ($library in $Lock.libraries)
    {
        $path = Resolve-LinuxFfmpegRepositoryPath -Root $payloadRoot -RelativePath $library.fileName -File
        [byte[]] $bytes = [IO.File]::ReadAllBytes($path)
        $admitted = @($Lock.archive.admittedFiles | Where-Object { $_.kind -ceq 'shared-library' -and $_.destination -ceq ('runtimes/linux-x64/native/' + $library.fileName) })
        Assert-LinuxFfmpegCondition ($admitted.Count -eq 1) "Linux admitted record is not unique for '$($library.fileName)'."
        Assert-LinuxFfmpegFile -Bytes $bytes -Length $admitted[0].length -Sha256 $admitted[0].sha256 -Context "Linux payload '$($library.fileName)'"
        $metadata = Read-LinuxFfmpegElf -Bytes $bytes -FileName $library.fileName
        Assert-LinuxFfmpegCondition ($metadata.Soname -ceq $library.elf.soname -and $metadata.Soname -ceq $library.fileName) "SONAME changed for '$($library.fileName)'."
        Assert-LinuxFfmpegExactSequence -Actual $metadata.Needed -Expected @($library.needed) -Context "$($library.fileName) DT_NEEDED order"
        Assert-LinuxFfmpegCondition ($metadata.Rows.Count -eq $library.dynamicExports.count) "Dynamic export count changed for '$($library.fileName)'."
        Assert-LinuxFfmpegCondition ($metadata.FunctionCount -eq $library.dynamicExports.functions -and $metadata.ObjectCount -eq $library.dynamicExports.objects) "Dynamic export kind count changed for '$($library.fileName)'."
        [string[]] $lockedLibraryRows = @($lockedRows | Where-Object { $_.StartsWith($library.fileName + "`t", [StringComparison]::Ordinal) })
        Assert-LinuxFfmpegCondition ($lockedLibraryRows.Count -eq $library.dynamicExports.count) "Locked dynamic export count changed for '$($library.fileName)'."
        [string[]] $sortedLibraryRows = @($lockedLibraryRows)
        [Array]::Sort($sortedLibraryRows, [StringComparer]::Ordinal)
        Assert-LinuxFfmpegExactSequence -Actual $metadata.Rows -Expected $sortedLibraryRows -Context "$($library.fileName) dynamic export members"
        [byte[]] $rowBytes = [Text.UTF8Encoding]::new($false).GetBytes([string]::Join("`r`n", $lockedLibraryRows) + "`r`n")
        Assert-LinuxFfmpegCondition ((Get-LinuxFfmpegSha256 -Bytes $rowBytes) -ceq $library.dynamicExports.sha256) "Dynamic export digest changed for '$($library.fileName)'."
        foreach ($requiredExport in $library.requiredExports)
        {
            Assert-LinuxFfmpegCondition ($metadata.ExportNames.Contains([string] $requiredExport)) "$($library.fileName) is missing required export '$requiredExport'."
        }
        foreach ($row in $metadata.Rows)
        {
            $allActualRows.Add($row)
        }
        $libraryBytes[$library.fileName] = $bytes
    }

    [string[]] $actualRows = @($allActualRows)
    [string[]] $sortedActualRows = @($actualRows)
    [string[]] $sortedLockedRows = @($lockedRows)
    [Array]::Sort($sortedActualRows, [StringComparer]::Ordinal)
    [Array]::Sort($sortedLockedRows, [StringComparer]::Ordinal)
    Assert-LinuxFfmpegExactSequence -Actual $sortedActualRows -Expected $sortedLockedRows -Context 'Linux ELF dynamic export set'

    $configurationLibrary = $Lock.capabilities.configuration.library
    $configurationBytes = $libraryBytes[$configurationLibrary]
    $configurationText = [string] $Lock.capabilities.configuration.text
    Assert-LinuxFfmpegCondition ($Lock.capabilities.configuration.length -eq [Text.Encoding]::ASCII.GetByteCount($configurationText)) 'Locked Linux configuration length changed.'
    Assert-LinuxFfmpegCondition ((Get-LinuxFfmpegSha256 -Bytes ([Text.Encoding]::ASCII.GetBytes($configurationText))) -ceq $Lock.capabilities.configuration.sha256) 'Locked Linux configuration digest changed.'
    $configurationPattern = [Text.Encoding]::ASCII.GetBytes($configurationText)
    Assert-LinuxFfmpegCondition ((Get-LinuxFfmpegAsciiOccurrenceCount -Bytes $configurationBytes -Pattern $configurationPattern) -eq 1) 'The embedded Linux FFmpeg configuration must occur exactly once.'
    foreach ($token in $Lock.capabilities.configuration.requiredTokens)
    {
        Assert-LinuxFfmpegCondition ($configurationText.Contains([string] $token, [StringComparison]::Ordinal)) "Locked Linux configuration is missing '$token'."
    }
    foreach ($token in $Lock.capabilities.configuration.forbiddenTokens)
    {
        Assert-LinuxFfmpegCondition (-not $configurationText.Contains([string] $token, [StringComparison]::Ordinal)) "Locked Linux configuration contains forbidden token '$token'."
    }

    foreach ($library in $Lock.libraries)
    {
        $logicalName = [regex]::Replace([string] $library.fileName, '\.so\..*$', '')
        $marker = @($Lock.capabilities.licenseMarkers | Where-Object { ([string] $_).StartsWith($logicalName + ' license:', [StringComparison]::Ordinal) })
        Assert-LinuxFfmpegCondition ($marker.Count -eq 1) "License marker is not unique for '$($library.fileName)'."
        $markerBytes = [Text.Encoding]::ASCII.GetBytes([string] $marker[0])
        Assert-LinuxFfmpegCondition ((Get-LinuxFfmpegAsciiOccurrenceCount -Bytes $libraryBytes[$library.fileName] -Pattern $markerBytes) -eq 1) "Embedded license marker changed for '$($library.fileName)'."
    }

    $manifestPath = Resolve-LinuxFfmpegRepositoryPath -Root $payloadRoot -RelativePath 'FFMPEG-VENDOR-MANIFEST.json' -File
    [byte[]] $manifestBytes = [IO.File]::ReadAllBytes($manifestPath)
    Assert-LinuxFfmpegCondition ((Get-LinuxFfmpegSha256 -Bytes $manifestBytes) -ceq '59E7406112A543F2EA49AD4DCEC09762DC795DD52CF6EEDF464F15C6B7EFFEDB') 'Linux runtime manifest SHA-256 changed.'
    $manifest = Read-LinuxFfmpegJsonFile -Path $manifestPath -Context 'Linux runtime manifest'
    $manifestText = [Text.UTF8Encoding]::new($false, $true).GetString($manifestBytes)
    Assert-LinuxFfmpegCondition (-not $manifestText.Contains("`r")) 'Linux runtime manifest must use LF line endings.'
    Assert-LinuxFfmpegCondition ($manifest.schemaVersion -eq 1 -and $manifest.profile -ceq $Lock.profile -and $manifest.archiveSha256 -ceq $Lock.archive.sha256) 'Linux runtime manifest archive identity changed.'
    Assert-LinuxFfmpegCondition ($manifest.buildIdentity -ceq $Lock.identity.buildIdentity -and $manifest.ffmpegVersion -ceq $Lock.identity.ffmpegVersion -and $manifest.sourceRevision -ceq $Lock.identity.sourceRevision) 'Linux runtime manifest build identity changed.'
    Assert-LinuxFfmpegCondition ($manifest.architecture -ceq $Lock.identity.architecture -and $manifest.linkage -ceq $Lock.identity.linkage -and $manifest.spdxLicense -ceq $Lock.identity.spdxLicense) 'Linux runtime manifest platform identity changed.'
    Assert-LinuxFfmpegExactSequence -Actual @($manifest.libraries | ForEach-Object fileName) -Expected @($Lock.libraries | ForEach-Object fileName) -Context 'Linux runtime manifest library order'
    for ($index = 0; $index -lt $Lock.libraries.Count; $index++)
    {
        $lockedLibrary = $Lock.libraries[$index]
        $manifestLibrary = $manifest.libraries[$index]
        $admitted = @($Lock.archive.admittedFiles | Where-Object { $_.kind -ceq 'shared-library' -and $_.destination -ceq ('runtimes/linux-x64/native/' + $lockedLibrary.fileName) })[0]
        Assert-LinuxFfmpegCondition ($manifestLibrary.fileName -ceq $lockedLibrary.fileName -and $manifestLibrary.length -eq $admitted.length -and $manifestLibrary.sha256 -ceq $admitted.sha256) "Linux runtime manifest file identity changed for '$($lockedLibrary.fileName)'."
        Assert-LinuxFfmpegCondition ($manifestLibrary.soname -ceq $lockedLibrary.elf.soname) "Linux runtime manifest SONAME changed for '$($lockedLibrary.fileName)'."
        Assert-LinuxFfmpegExactSequence -Actual @($manifestLibrary.needed) -Expected @($lockedLibrary.needed) -Context "$($lockedLibrary.fileName) manifest DT_NEEDED"
        Assert-LinuxFfmpegCondition ($manifestLibrary.dynamicExportCount -eq $lockedLibrary.dynamicExports.count -and $manifestLibrary.dynamicExportSetSha256 -ceq $lockedLibrary.dynamicExports.sha256) "Linux runtime manifest exports changed for '$($lockedLibrary.fileName)'."
    }
    Assert-LinuxFfmpegCondition ($manifest.configurationSha256 -ceq $Lock.capabilities.configuration.sha256 -and $manifest.dynamicExportAllowlistSha256 -ceq $Lock.dynamicExportAllowlist.sha256) 'Linux runtime manifest evidence hashes changed.'
    Assert-LinuxFfmpegExactSequence -Actual @($manifest.requiredConfigurationTokens) -Expected @($Lock.capabilities.configuration.requiredTokens) -Context 'Manifest required configuration tokens'
    Assert-LinuxFfmpegExactSequence -Actual @($manifest.forbiddenConfigurationTokens) -Expected @($Lock.capabilities.configuration.forbiddenTokens) -Context 'Manifest forbidden configuration tokens'
    Assert-LinuxFfmpegExactSequence -Actual @($manifest.licenseMarkers) -Expected @($Lock.capabilities.licenseMarkers) -Context 'Manifest license markers'
    Assert-LinuxFfmpegCondition ($manifest.exportSetEncoding -ceq $Lock.exportSetEncoding) 'Linux runtime manifest export encoding changed.'

    $licenseAdmitted = @($Lock.archive.admittedFiles | Where-Object kind -ceq 'license')
    Assert-LinuxFfmpegCondition ($licenseAdmitted.Count -eq 1) 'Linux archive license admission is not unique.'
    $licensePath = Resolve-LinuxFfmpegRepositoryPath -Root $projectRoot -RelativePath $Lock.legal.licensePath -File
    [byte[]] $licenseBytes = [IO.File]::ReadAllBytes($licensePath)
    Assert-LinuxFfmpegFile -Bytes $licenseBytes -Length $licenseAdmitted[0].length -Sha256 $licenseAdmitted[0].sha256 -Context 'Committed Linux LGPL license'
    $licenseText = [Text.UTF8Encoding]::new($false, $true).GetString($licenseBytes)
    Assert-LinuxFfmpegCondition ($licenseText.Contains('GNU LESSER GENERAL PUBLIC LICENSE') -and $licenseText.Contains('Version 3, 29 June 2007')) 'Committed LGPL marker changed.'

    $sourceOfferPath = Resolve-LinuxFfmpegRepositoryPath -Root $Root -RelativePath $Lock.legal.sourceOffer.path -File
    [byte[]] $sourceOfferBytes = [IO.File]::ReadAllBytes($sourceOfferPath)
    Assert-LinuxFfmpegFile -Bytes $sourceOfferBytes -Length $Lock.legal.sourceOffer.length -Sha256 $Lock.legal.sourceOffer.sha256 -Context 'Linux written source offer'
    $sourceOfferText = [Text.UTF8Encoding]::new($false, $true).GetString($sourceOfferBytes)
    foreach ($token in @($Lock.archive.fileName, $Lock.archive.sha256, $Lock.identity.buildIdentity, $Lock.identity.sourceRevision, $Lock.capabilities.configuration.sha256, $Lock.capabilities.configuration.text, 'three years', 'Replacement'))
    {
        Assert-LinuxFfmpegCondition ($sourceOfferText.Contains([string] $token, [StringComparison]::Ordinal)) "Linux written source offer is missing '$token'."
    }
    Assert-LinuxFfmpegCondition (-not $sourceOfferText.Contains('packageVersion', [StringComparison]::OrdinalIgnoreCase)) 'Linux written source offer cannot contain a packageVersion key.'

    $projectFilePath = Resolve-LinuxFfmpegRepositoryPath -Root $Root -RelativePath 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj' -File
    $targetsPath = Resolve-LinuxFfmpegRepositoryPath -Root $Root -RelativePath 'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/buildTransitive/Maomi.LLM.Runtime.Vision.Video.FFmpeg.targets' -File
    $projectText = [IO.File]::ReadAllText($projectFilePath)
    $targetsText = [IO.File]::ReadAllText($targetsPath)
    Assert-LinuxFfmpegCondition ($projectText.Contains('notices/FFMPEG-LINUX-SOURCE-OFFER.md') -and $projectText.Contains('PackagePath="notices/FFMPEG-LINUX-SOURCE-OFFER.md"')) 'Linux source offer is missing from NuGet packaging.'
    Assert-LinuxFfmpegCondition ($targetsText.Contains('..\notices\FFMPEG-LINUX-SOURCE-OFFER.md')) 'Linux source offer is missing from transitive copy targets.'
}

if ([string]::IsNullOrWhiteSpace($RepositoryRoot))
{
    $RepositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}
$RepositoryRoot = [IO.Path]::GetFullPath($RepositoryRoot)
Assert-LinuxFfmpegNoReparsePoint -Path $RepositoryRoot

$lockPath = Resolve-LinuxFfmpegRepositoryPath -Root $RepositoryRoot -RelativePath 'tools/video/ffmpeg-vendor-linux-x64.lock.json' -File
$lock = Read-LinuxFfmpegJsonFile -Path $lockPath -Context 'Linux vendor lock'
Assert-LinuxFfmpegLock -Lock $lock -Root $RepositoryRoot

$entryAllowlistPath = Resolve-LinuxFfmpegRepositoryPath -Root $RepositoryRoot -RelativePath $Lock.archive.entryAllowlist.path -File
[byte[]] $entryAllowlistBytes = [IO.File]::ReadAllBytes($entryAllowlistPath)
Assert-LinuxFfmpegFile -Bytes $entryAllowlistBytes -Length $Lock.archive.entryAllowlist.length -Sha256 $Lock.archive.entryAllowlist.sha256 -Context 'Linux archive entry allowlist'
[string[]] $expectedArchiveEntries = Read-LinuxFfmpegCanonicalLines -Path $entryAllowlistPath -LineEnding LF -Context 'Linux archive entry allowlist'
Assert-LinuxFfmpegCondition ($expectedArchiveEntries.Count -eq $Lock.archive.entryAllowlist.entryCount) 'Linux archive entry allowlist count changed.'
Assert-LinuxFfmpegPayload -Lock $lock -Root $RepositoryRoot

if (-not [string]::IsNullOrWhiteSpace($ArchivePath))
{
    $resolvedArchive = [IO.Path]::GetFullPath($ArchivePath)
    Assert-LinuxFfmpegCondition ([IO.File]::Exists($resolvedArchive)) "Linux vendor archive is missing: '$resolvedArchive'."
    Assert-LinuxFfmpegArchive -Archive $resolvedArchive -Lock $lock -ExpectedEntries $expectedArchiveEntries -Root $RepositoryRoot
}

Write-Host 'PASS Linux FFmpeg vendor payload.'
if (-not [string]::IsNullOrWhiteSpace($ArchivePath))
{
    Write-Host 'PASS Linux FFmpeg vendor tar.xz archive.'
}
