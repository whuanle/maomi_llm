using namespace System.Reflection.PortableExecutable
using namespace System.Reflection.Metadata
using namespace System.Reflection.Metadata.Ecma335

# Compare the complete timed and packaged PE images except the deterministic
# build IDs. Reject layouts other than this SDK's single-module portable PDB.
param([Parameter(Mandatory)][string]$Timed, [Parameter(Mandatory)][string]$Packaged)
$ErrorActionPreference = 'Stop'

function Get-JevBuildRecord([string]$Path) {
    $bytes = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $Path))
    $pe = [PEReader]::new([IO.MemoryStream]::new($bytes, $false))
    try {
        $meta = [PEReaderExtensions]::GetMetadataReader($pe)
        $headers = $pe.PEHeaders
        $dir = $pe.ReadDebugDirectory()
        if ($dir.Count -ne 3 -or $dir[0].Type -ne 'CodeView' -or $dir[1].Type -ne 'PdbChecksum' -or
            $dir[2].Type -ne 'Reproducible' -or $dir[1].DataSize -ne 39 -or
            $pe.ReadPdbChecksumDebugDirectoryData($dir[1]).AlgorithmName -ne 'SHA256' -or
            [MetadataReaderExtensions]::GetHeapSize($meta, [HeapIndex]::Guid) -ne 16) {
            throw "Unexpected PE layout in $Path"
        }
        $guid = $headers.MetadataStartOffset + [MetadataReaderExtensions]::GetHeapMetadataOffset($meta, [HeapIndex]::Guid)
        [int]$debugOffset = 0
        if (!$headers.TryGetDirectoryOffset($headers.PEHeader.DebugTableDirectory, [ref]$debugOffset) -or
            [Guid]::new([byte[]]$bytes[$guid..($guid+15)]) -ne $meta.GetGuid($meta.GetModuleDefinition().Mvid)) {
            throw "Invalid debug directory or module ID in $Path"
        }
        $result = [ordered]@{ sha256 = [Convert]::ToHexStringLower([Security.Cryptography.SHA256]::HashData($bytes)) }
        $fields = [ordered]@{
            coffStamp = @(($headers.CoffHeaderStartOffset + 4), 4)
            mvid = @($guid, 16)
            debugStamp = @(($debugOffset + 4), 4)
            codeViewGuid = @(($dir[0].DataPointer + 4), 16)
            pdbChecksum = @(($dir[1].DataPointer + 7), 32)
        }
        foreach ($name in $fields.Keys) {
            $offset, $size = $fields[$name]
            $result[$name] = @{ offset = $offset; hex = [Convert]::ToHexStringLower($bytes, $offset, $size) }
            [Array]::Clear($bytes, $offset, $size)
        }
        $result.normalized = [Convert]::ToHexStringLower([Security.Cryptography.SHA256]::HashData($bytes))
        return $result
    } finally {
        $pe.Dispose()
    }
}

$a = Get-JevBuildRecord $Timed
$b = Get-JevBuildRecord $Packaged
if ($a.normalized -ne $b.normalized) { throw 'Assembly contents differ outside the build IDs' }
[ordered]@{ timed = $a; packaged = $b } | ConvertTo-Json -Depth 4
