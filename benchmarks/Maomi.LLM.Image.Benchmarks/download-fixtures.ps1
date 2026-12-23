param(
    [string]$OutputDirectory = "artifacts/image-benchmark/input"
)

$ErrorActionPreference = "Stop"
$fixtures = @(
    [pscustomobject]@{ Name = "baboon.jpg"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/baboon.jpg"; Sha256 = "1a1dd18d78eec44420af3b0b7f08ee3d41c982916cae3ce203d7ff35d754cc0f" },
    [pscustomobject]@{ Name = "box_in_scene.png"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/box_in_scene.png"; Sha256 = "8b0225ff76244a42bd1400c0904f8b7afea7d97b7d8115495e42e98ad347bd51" },
    [pscustomobject]@{ Name = "fruits.jpg"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/fruits.jpg"; Sha256 = "9c031d80a1c52da5eca790db896baffec6a7e52bf786cdb7bbfca5c7f880e6a1" },
    [pscustomobject]@{ Name = "graf1.png"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/graf1.png"; Sha256 = "1504b769303c7bde00fa578eeaad3c68e02aceabeb1242e556f1f8d19e4bdea5" },
    [pscustomobject]@{ Name = "graf3.png"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/graf3.png"; Sha256 = "492e0e96f21748d093e1a29f4dbfd46528bd75966937e85ce7c8abc0f361fc15" },
    [pscustomobject]@{ Name = "lena.jpg"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/lena.jpg"; Sha256 = "7de7ed51a1594fff247f4cae2301eceacf5313d6011e37b4a4c8733f7bb72c07" },
    [pscustomobject]@{ Name = "sudoku.png"; Url = "https://raw.githubusercontent.com/opencv/opencv/5.x/samples/data/sudoku.png"; Sha256 = "3cd9ab173f7178c0a16bba9f867062b58b5d60918d5aeb8ced85cba0b24c353a" },
    [pscustomobject]@{ Name = "basi4a08.png"; Url = "https://raw.githubusercontent.com/gagern/pngjs2/master/test/in/basi4a08.png"; Sha256 = "dfae01a4548e30519157bb51ce29d4de3b35b74288e9568b4d5911de01c6048b" },
    [pscustomobject]@{ Name = "basi6a08.png"; Url = "https://raw.githubusercontent.com/gagern/pngjs2/master/test/in/basi6a08.png"; Sha256 = "fe70ea20c8447e82abb7bc9dd05344a61a4631cc69e0974378df8f6263af0337" },
    [pscustomobject]@{ Name = "bgai4a08.png"; Url = "https://raw.githubusercontent.com/gagern/pngjs2/master/test/in/bgai4a08.png"; Sha256 = "dfae01a4548e30519157bb51ce29d4de3b35b74288e9568b4d5911de01c6048b" },
    [pscustomobject]@{ Name = "tbwn3p08.png"; Url = "https://raw.githubusercontent.com/gagern/pngjs2/master/test/in/tbwn3p08.png"; Sha256 = "978b28cec43bd219517083b63661bb30a7b9cdf9fd4476ab4e70844565980d51" }
)

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
foreach ($fixture in $fixtures)
{
    $path = Join-Path $OutputDirectory $fixture.Name
    & curl.exe --fail --location --silent --show-error --output $path $fixture.Url
    if ($LASTEXITCODE -ne 0)
    {
        throw "Download failed for $($fixture.Name)."
    }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $fixture.Sha256)
    {
        throw "SHA-256 mismatch for $($fixture.Name): $actual."
    }
}

$fixtures | Sort-Object Name | ForEach-Object { "$($_.Sha256)  $($_.Name)" } |
    Set-Content -LiteralPath (Join-Path $OutputDirectory "SHA256SUMS.txt")
Write-Host "Downloaded and verified $($fixtures.Count) fixtures in $OutputDirectory."
