[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)]
    [string] $PayloadRoot,
    [Parameter(Mandatory = $true)]
    [string] $OutputPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$readelf = Get-Command readelf -ErrorAction Stop
[string[]] $fileNames = @(
    'libavformat.so.61',
    'libavcodec.so.61',
    'libavutil.so.59',
    'libswscale.so.8',
    'libswresample.so.5'
)
$rows = [Collections.Generic.List[string]]::new()

foreach ($fileName in $fileNames)
{
    $path = Join-Path $PayloadRoot $fileName
    if (-not [IO.File]::Exists($path))
    {
        throw "Linux FFmpeg payload file is missing at '$path'."
    }

    [string] $soname = ''
    foreach ($line in @(& $readelf.Source -d $path))
    {
        if ($line -match '\(SONAME\).*\[([^]]+)\]')
        {
            $soname = $Matches[1]
        }
    }
    if ($soname -cne $fileName)
    {
        throw "ELF SONAME '$soname' does not match payload filename '$fileName'."
    }

    foreach ($line in @(& $readelf.Source --dyn-syms --wide $path))
    {
        if ($line -notmatch '^\s*\d+:\s+[0-9a-fA-F]+\s+\d+\s+(\S+)\s+(GLOBAL|WEAK)\s+(\S+)\s+(\S+)\s+(.+)$')
        {
            continue
        }

        $type = $Matches[1]
        $bind = $Matches[2]
        $visibility = $Matches[3]
        $index = $Matches[4]
        $name = $Matches[5].Trim()
        if ($index -ceq 'UND' -or $name.Length -eq 0)
        {
            continue
        }

        $version = ''
        if ($name -match '^(.+?)@@([^@]+)$' -or $name -match '^(.+?)@([^@]+)$')
        {
            $name = $Matches[1]
            $version = $Matches[2]
        }

        $rows.Add("$soname`t$name`t$version`t$type`t$bind`t$visibility`t$index")
    }
}

[string[]] $sortedRows = @($rows | Sort-Object)
if ($sortedRows.Count -ne 984)
{
    throw "Linux FFmpeg dynamic export row count is $($sortedRows.Count), expected 984."
}

$text = [string]::Join("`r`n", $sortedRows) + "`r`n"
$outputDirectory = Split-Path -Parent $OutputPath
if (-not [string]::IsNullOrEmpty($outputDirectory) -and -not [IO.Directory]::Exists($outputDirectory))
{
    [IO.Directory]::CreateDirectory($outputDirectory) | Out-Null
}
[IO.File]::WriteAllBytes($OutputPath, [Text.UTF8Encoding]::new($false).GetBytes($text))
Write-Host "Wrote $($sortedRows.Count) Linux FFmpeg dynamic export rows to '$OutputPath'."
