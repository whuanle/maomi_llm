param(
    [Parameter(Mandatory)][string]$SourceGgufRoot,
    [string]$ModelRoot = 'G:/models/maomi-bench'
)
$ErrorActionPreference = 'Stop'
$manifestPath = Join-Path $PSScriptRoot 'models.json'
$matrix = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
foreach ($model in ($matrix.models | Where-Object expectedSupported)) {
    $source = Join-Path $SourceGgufRoot ([IO.Path]::GetFileName($model.path))
    if ((Get-Item -LiteralPath $source).Length -ne $model.bytes -or (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $model.sha256) {
        throw "Source length/SHA mismatch: $source"
    }
    $target = Join-Path $ModelRoot $model.path
    New-Item -ItemType Directory -Force -Path ([IO.Path]::GetDirectoryName($target)) | Out-Null
    if (-not (Test-Path -LiteralPath $target)) { Copy-Item -LiteralPath $source -Destination $target }
    if ((Get-Item -LiteralPath $target).Length -ne $model.bytes -or (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $model.sha256) {
        throw "Target length/SHA mismatch: $target"
    }
    Write-Output "Verified $target"
}
# Preserve the historical GGUF-only container-rejection matrix. The current Core
# recognizes native safetensors, so its architecture-rejection expectations have a new file.
$localManifest = Join-Path $ModelRoot 'embedding-matrix-v2.json'
if (Test-Path -LiteralPath $localManifest) {
    if ((Get-FileHash -LiteralPath $localManifest).Hash -ne (Get-FileHash -LiteralPath $manifestPath).Hash) {
        throw "Existing matrix differs: $localManifest"
    }
}
else { Copy-Item -LiteralPath $manifestPath -Destination $localManifest }
