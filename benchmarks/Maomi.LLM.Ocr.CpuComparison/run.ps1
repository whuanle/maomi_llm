param(
    [Parameter(Mandatory)][string]$SimdRoot,
    [Parameter(Mandatory)][string]$CorpusDir,
    [Parameter(Mandatory)][string]$V5,
    [Parameter(Mandatory)][string]$V6,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$SimdReferenceDir,
    [switch]$Fp32
)
$ErrorActionPreference = 'Stop'
$SimdRoot = (Resolve-Path $SimdRoot).Path
$CorpusDir = (Resolve-Path $CorpusDir).Path
$V5 = (Resolve-Path $V5).Path
$V6 = (Resolve-Path $V6).Path
$root = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath (Join-Path $root 'simd-provenance.json')) {
    throw 'Refusing to overwrite stale Simd provenance. Choose a fresh output directory.'
}
. "$PSScriptRoot/Invoke-OcrBenchmark.ps1"
. "$PSScriptRoot/Assert-SimdProvenance.ps1"
$simdProvenance = Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir
if (!(Test-Path $root)) {
    python "$PSScriptRoot/prepare.py" $CorpusDir $V5 $root
    if ($LASTEXITCODE) { throw 'Input preparation failed' }
}
if ((Get-FileHash "$root/data/rows.tsv").Hash -ne '99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeB5a96fe1b') {
    throw 'Corpus differs from the pinned 176 lines. Check fonts and Python packages.'
}
if ((Test-Path "$root/v5") -or (Test-Path "$root/v6")) { throw 'Use a fresh output directory.' }
function Assert-SourceHash([string]$path, [string]$expected) {
    if ((Get-FileHash $path).Hash -ne $expected) { throw "Unexpected file $path" }
}
Assert-SourceHash "$V5/original.onnx" '243a0f06d826761323e9045e9b113ab2c191c3aa50565585e628300b8eda0224'
Assert-SourceHash "$V6/original.onnx" '9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6'
Assert-SourceHash "$root/dict.txt" 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b'
Assert-SourceHash "$root/dict-v6.txt" '2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc'
Assert-SourceHash "$V5/model-f32.gguf" '48d77c63ba70617f9f51aa693de53df5a7067be2fdef712ba7131c6737a09a1c'
Assert-SourceHash "$V6/model-f32.gguf" 'b6e3f78219bc2c20b4038542b2b43411038fb990f3d0d3f26a3d214d4ab9a055'
$project = 'Maomi.LLM.Ocr.CpuComparison'
$reference = if ($SimdReferenceDir) { "-p:SimdReferenceDir=$((Resolve-Path $SimdReferenceDir).Path)" } else { $null }
dotnet build "$PSScriptRoot/$project.csproj" -c Release --artifacts-path "$root/build" "-p:SimdRoot=$SimdRoot" $reference -p:NuGetAudit=false -v:q
if ($LASTEXITCODE) { throw 'Build failed' }
$app = "$root/build/bin/$project/release/$project.exe"
Assert-SimdProvenance -SimdRoot $SimdRoot -SimdReferenceDir $SimdReferenceDir `
    -BuiltOutputDir (Split-Path $app -Parent) | Out-Null
$simdProvenance | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$root/simd-provenance.json" -Encoding utf8
$settings = @{DOTNET_PROCESSOR_COUNT='1'; DOTNET_TieredCompilation='0'; SIMD_OCR_BACKEND='cpu'; OCR_DIAG='0'; MAOMI_DEDICATED='0'; MAOMI_FP32=([int]$Fp32.IsPresent).ToString()}
$previous = @{}
function Invoke-LineBenchmark($engine,$lanes,$count,$repeat,$warm,$name) {
    $file = "$root/$version/$name.json"
    $env:DOTNET_PROCESSOR_COUNT = "$lanes"
    Invoke-OcrBenchmark -Application $app -ResultPath $file -BenchmarkArguments @(
        $engine, $lanes, $count, $repeat, $warm, $file, $version, $model, $dictionary, "$root/data"
    )
    if ($LASTEXITCODE) { throw "Failed $version $name" }
}
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    foreach ($version in 'v5','v6') {
        New-Item -ItemType Directory -Path "$root/$version" | Out-Null
        $model = if ($version -eq 'v5') { $V5 } else { $V6 }
        $dictionary = if ($version -eq 'v5') { "$root/dict.txt" } else { "$root/dict-v6.txt" }
        foreach ($i in 1..3) {
            $order = if ($i -eq 2) { 'maomi','simd' } else { 'simd','maomi' }
            foreach ($engine in $order) { Invoke-LineBenchmark $engine 1 6 4 4 "single-$engine-$i" }
        }
        foreach ($i in 1..3) {
            $order = switch ($i) {
                1 { 'simd','maomi','dedicated' }
                2 { 'maomi','dedicated','simd' }
                3 { 'dedicated','simd','maomi' }
            }
            foreach ($mode in $order) {
                if ($mode -eq 'dedicated') {
                    $env:MAOMI_DEDICATED='1'
                    Invoke-LineBenchmark maomi 4 176 1 2 "four-dedicated-$i"
                    $env:MAOMI_DEDICATED='0'
                } else {
                    Invoke-LineBenchmark $mode 4 176 1 2 "four-$mode-$i"
                }
            }
        }
        foreach ($engine in 'maomi','simd') { Invoke-LineBenchmark $engine 1 176 1 4 "full-$engine" }
    }
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
}
python "$PSScriptRoot/evaluate.py" $root
if ($LASTEXITCODE) { throw 'Validation failed' }
