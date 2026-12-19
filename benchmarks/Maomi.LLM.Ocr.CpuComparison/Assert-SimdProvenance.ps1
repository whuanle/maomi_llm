function Assert-SimdProvenance {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$SimdRoot,
        [string]$SimdReferenceDir,
        [string]$BuiltOutputDir
    )

    $manifestPath = Join-Path $PSScriptRoot 'simd-provenance.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $root = [IO.Path]::GetFullPath($SimdRoot)
    $project = Join-Path $root 'src/Sdcb.SimdPaddleOCR/Sdcb.SimdPaddleOCR.csproj'
    $referenceMode = -not [string]::IsNullOrWhiteSpace($SimdReferenceDir)
    if (-not $referenceMode) {
        if (-not (Test-Path -LiteralPath (Join-Path $root '.git'))) {
            throw 'Simd source checkout is unavailable. Supply -SimdReferenceDir containing the pinned DLLs.'
        }
        $head = (git -C $root rev-parse HEAD).Trim()
        if ($LASTEXITCODE -or $head -ne $manifest.commit) {
            throw "SimdPaddleOCR must be at $($manifest.commit); found $head."
        }
        $buildInputs = @('src', 'Directory.Build.props', 'Directory.Build.targets', 'global.json', '.gitmodules')
        $dirty = @(git -C $root status --porcelain --untracked-files=all -- $buildInputs 2>$null)
        if ($dirty.Count -ne 0) {
            throw 'SimdPaddleOCR build inputs are dirty. Restore those inputs or use -SimdReferenceDir.'
        }
        $submodules = @(git -C $root submodule status --recursive 2>$null)
        if ($LASTEXITCODE -or $submodules.Count -eq 0 -or
            -not ($submodules | Where-Object { $_ -match $manifest.simdOnnxCommit })) {
            throw "SimdOnnx submodule must be at $($manifest.simdOnnxCommit)."
        }
        if (-not (Test-Path -LiteralPath $project -PathType Leaf)) {
            throw 'Pinned Simd source project is missing.'
        }
    }

    $assemblyDir = if ($referenceMode) { [IO.Path]::GetFullPath($SimdReferenceDir) } else { $null }
    $assemblyIdentity = @()
    if ($referenceMode) {
        if (-not (Test-Path -LiteralPath $assemblyDir -PathType Container)) {
            throw "Pinned Simd reference directory is unavailable: $assemblyDir"
        }
        foreach ($name in $manifest.assemblies.PSObject.Properties.Name) {
            $path = Join-Path $assemblyDir $name
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing pinned Simd assembly: $path" }
            $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
            $expected = [string]$manifest.assemblies.$name
            if ($actual -ne $expected) { throw "Pinned Simd assembly hash mismatch for ${name}: $actual" }
            $version = [Diagnostics.FileVersionInfo]::GetVersionInfo($path).ProductVersion
            if ($version -notmatch [regex]::Escape($manifest.commit)) {
                throw "Pinned Simd assembly provenance mismatch for ${name}: $version"
            }
            $assemblyIdentity += [pscustomobject][ordered]@{
                name = $name
                path = [IO.Path]::GetFullPath($path)
                bytes = (Get-Item -LiteralPath $path).Length
                sha256 = $actual.ToLowerInvariant()
                productVersion = $version
            }
        }
    }

    if ($BuiltOutputDir) {
        foreach ($name in $manifest.assemblies.PSObject.Properties.Name) {
            $path = Join-Path ([IO.Path]::GetFullPath($BuiltOutputDir)) $name
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Build omitted Simd assembly: $path" }
            $version = [Diagnostics.FileVersionInfo]::GetVersionInfo($path).ProductVersion
            if ($version -notmatch [regex]::Escape($manifest.commit)) {
                throw "Built Simd assembly provenance mismatch for ${name}: $version"
            }
            if ($referenceMode) {
                $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
                if ($actual -ne [string]$manifest.assemblies.$name) {
                    throw "Built Simd assembly changed from its pinned input: $name"
                }
            }
        }
    }

    [pscustomobject][ordered]@{
        schemaVersion = 1
        mode = if ($referenceMode) { 'pinned-dll' } else { 'source' }
        commit = $manifest.commit
        simdOnnxCommit = $manifest.simdOnnxCommit
        referenceDir = $assemblyDir
        manifest = [IO.Path]::GetFullPath($manifestPath)
        assemblies = $manifest.assemblies
        assemblyIdentity = $assemblyIdentity
    }
}
