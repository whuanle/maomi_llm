param(
    [string]$OutputDirectory = "artifacts/image-benchmark/datasets/tensorflow-flowers",
    [ValidateRange(1, 64)]
    [int]$Segments = 24
)

$ErrorActionPreference = "Stop"
$url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
$expectedLength = [long]228813984
$expectedSha256 = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"
$expectedImageCount = 3670

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$archive = Join-Path $OutputDirectory "flower_photos.tgz"
if ((Test-Path -LiteralPath $archive) -and
    (Get-Item -LiteralPath $archive).Length -eq $expectedLength -and
    (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expectedSha256)
{
    Write-Host "Using existing verified archive $archive."
}
else
{
    $segmentSize = [math]::Ceiling($expectedLength / $Segments)
    $jobs = @()
    for ($index = 0; $index -lt $Segments; $index++)
    {
        [long]$start = $index * $segmentSize
        if ($start -ge $expectedLength)
        {
            break
        }

        [long]$end = [math]::Min($expectedLength - 1, $start + $segmentSize - 1)
        $part = Join-Path $OutputDirectory ("flower_photos.tgz.part{0:D2}" -f $index)
        $expectedPartLength = $end - $start + 1
        if ((Test-Path -LiteralPath $part) -and (Get-Item -LiteralPath $part).Length -eq $expectedPartLength)
        {
            continue
        }

        $jobs += Start-Job -Name "flower-segment-$index" -ScriptBlock {
            param($Url, $Start, $End, $Path)
            & curl.exe --fail --location --silent --range "$Start-$End" --output $Path $Url 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0)
            {
                throw "Download failed for bytes $Start-$End."
            }
        } -ArgumentList $url, $start, $end, $part
    }

    if ($jobs.Count -gt 0)
    {
        Wait-Job -Job $jobs | Out-Null
        foreach ($job in $jobs)
        {
            Receive-Job -Job $job -ErrorAction SilentlyContinue | Out-Null
            if ($job.State -eq "Failed")
            {
                throw "Download job '$($job.Name)' failed."
            }
            Remove-Job -Job $job
        }
    }

    $parts = @(Get-ChildItem -LiteralPath $OutputDirectory -Filter "flower_photos.tgz.part*" |
        Sort-Object Name)
    $stream = [IO.File]::Create($archive)
    try
    {
        foreach ($part in $parts)
        {
            $partStream = [IO.File]::OpenRead($part.FullName)
            try
            {
                $partStream.CopyTo($stream)
            }
            finally
            {
                $partStream.Dispose()
            }
        }
    }
    finally
    {
        $stream.Dispose()
    }

    if ((Get-Item -LiteralPath $archive).Length -ne $expectedLength)
    {
        throw "Combined archive length mismatch."
    }
    foreach ($part in $parts)
    {
        Remove-Item -LiteralPath $part.FullName -Force
    }
}

$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne $expectedSha256)
{
    throw "SHA-256 mismatch: $hash."
}
$images = Join-Path $OutputDirectory "flower_photos"
if (-not (Test-Path -LiteralPath $images))
{
    & tar.exe -xzf $archive -C $OutputDirectory
    if ($LASTEXITCODE -ne 0)
    {
        throw "Archive extraction failed."
    }
}

$imageCount = @(Get-ChildItem -LiteralPath $images -Recurse -File |
    Where-Object { $_.Extension -ieq ".jpg" -or $_.Extension -ieq ".jpeg" }).Count
if ($imageCount -ne $expectedImageCount)
{
    throw "Expected $expectedImageCount images, found $imageCount."
}
Write-Host "Ready: $imageCount images, $expectedLength bytes, SHA-256 $hash."
