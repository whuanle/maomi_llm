param (
    [string]$Lab = 'G:/mt-lab'
)
$ErrorActionPreference = 'Stop'
foreach ($name in ('Marian','M2M100')) {
    foreach ($build in ('check','release','encoder/scheduling')) {
        $path = Join-Path $Lab "$build/bin/Runner/release/Maomi.LLM.Runtime.Translation.$name.dll"
        $stream = [System.IO.File]::OpenRead($path)
        $pe = [System.Reflection.PortableExecutable.PEReader]::new($stream)
        $hash = [System.Security.Cryptography.IncrementalHash]::CreateHash('SHA256')
        try {
            $metadata = [System.Reflection.Metadata.PEReaderExtensions]::GetMetadataReader($pe)
            $count = 0
            foreach ($handle in $metadata.MethodDefinitions) {
                $method = $metadata.GetMethodDefinition($handle)
                if ($method.RelativeVirtualAddress -eq 0) { continue }
                $body = [System.Reflection.Metadata.PEReaderExtensions]::GetMethodBody($pe, $method.RelativeVirtualAddress)
                $bytes = $pe.GetSectionData($method.RelativeVirtualAddress).GetContent(0, $body.Size)
                $hash.AppendData([BitConverter]::GetBytes($body.Size))
                $hash.AppendData([byte[]]$bytes)
                $count++
            }
            [PSCustomObject]@{
                package = $name
                build = $build
                dll = (Get-FileHash -LiteralPath $path).Hash
                methods = $count
                bodies = [Convert]::ToHexString($hash.GetHashAndReset())
            }
        } finally {
            $hash.Dispose()
            $pe.Dispose()
            $stream.Dispose()
        }
    }
}
