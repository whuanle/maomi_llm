param(
    [string]$ModelRoot = 'G:\models\maomi-bench',
    [string]$OutputDirectory = 'artifacts\ocr-ppocrv4-family\bench',
    [ValidateRange(1, 10000)][int]$Iterations = 30,
    [ValidateRange(0, 1000)][int]$Warmup = 3,
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$previousTieredCompilation = $env:DOTNET_TieredCompilation
Push-Location $repoRoot
try {
    # Avoid Tier0/OSR transitions dominating the short scalar neural workload.
    $env:DOTNET_TieredCompilation = '0'
    New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
    $OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
    if (!$SkipBuild) {
        & dotnet build benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks -c Release --nologo --artifacts-path (Join-Path $OutputDirectory 'build')
        if ($LASTEXITCODE -ne 0) { throw 'ben build failed.' }
    }
    $sourceBin = if ($SkipBuild) { Join-Path $repoRoot 'benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks/bin/Release/net11.0' } else { Join-Path $OutputDirectory 'build/bin/Maomi.LLM.Ocr.PpOcrV4.Benchmarks/release' }
    # A frozen copy avoids locking the shared build outputs during other chats' builds.
    $snapshot = Join-Path $OutputDirectory ('ben-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $snapshot | Out-Null
    Get-ChildItem -LiteralPath $sourceBin -File | Copy-Item -Destination $snapshot
    $ben = Join-Path $snapshot 'Maomi.LLM.Ocr.PpOcrV4.Benchmarks.dll'
    $baselineRoot = Join-Path $ModelRoot '_engine-baseline\pp-ocrv4'
    New-Item -ItemType Directory -Force -Path $baselineRoot | Out-Null
    $sources = @(
        'artifacts/models/gguf/rec-f32.gguf',
        'artifacts/models/gguf/rec-tensor-map.json',
        'artifacts/models/gguf/det320-f32-v2.gguf',
        'artifacts/models/gguf/det640-f32-v2.gguf',
        'artifacts/models/ocr/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx',
        'artifacts/models/ocr/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx',
        'artifacts/models/ocr/README.md'
    )
    $staged = @($sources | ForEach-Object {
        $source = (Resolve-Path -LiteralPath $_).Path
        $destination = Join-Path $baselineRoot (Split-Path $source -Leaf)
        $hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        if (Test-Path -LiteralPath $destination) {
            if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash) { throw "Existing baseline differs: $destination" }
        } else { Copy-Item -LiteralPath $source -Destination $destination }
        [ordered]@{ file = (Split-Path $source -Leaf); source = $source; bytes = (Get-Item -LiteralPath $source).Length; sha256 = $hash }
    })
    [ordered]@{
        note = 'Existing frozen PP-OCRv4 assets staged without changing weights. Recognition only is publicly executable; detector profiles remain unsupported. See source contract and export metadata for upstream provenance.'
        sourceContract = (Join-Path $repoRoot 'docs/models/ocr-rec-reference.md')
        files = $staged
    } | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 (Join-Path $baselineRoot 'manifest.json')

    $buildPaths = @($ben) + @(Get-ChildItem (Split-Path $ben) -Filter 'Maomi.LLM.Runtime*.dll' | ForEach-Object FullName) + @(
        'benchmarks/Maomi.LLM.Benchmarks/OcrBenchmark.cs', 'benchmarks/Maomi.LLM.Benchmarks/OcrCompatibility.cs',
        'benchmarks/Maomi.LLM.Benchmarks/Program.cs', 'tools/model-bench/run_ocr.ps1',
        'benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks/Program.cs',
        'benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks/Maomi.LLM.Ocr.PpOcrV4.Benchmarks.csproj',
        'tests/fixtures/real-models/ocr/manifest.json', 'global.json', 'Directory.Build.props'
    ) + @(Get-ChildItem src/Maomi.LLM.Runtime.Ocr,src/Maomi.LLM.Runtime.Ocr.PpOcrV4 -Filter '*.cs' -Recurse | Where-Object { $_.FullName -notmatch '[\\/]obj[\\/]' } | ForEach-Object FullName)
    [ordered]@{
        timestamp = (Get-Date -Format o)
        sdk = (& dotnet --version)
        tieredCompilation = $env:DOTNET_TieredCompilation
        cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
        baseline = $baselineRoot
        files = @($buildPaths | ForEach-Object {
            [ordered]@{ path = (Resolve-Path -LiteralPath $_).Path; bytes = (Get-Item -LiteralPath $_).Length; sha256 = (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLowerInvariant() }
        })
    } | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 (Join-Path $OutputDirectory 'build.json')

    & dotnet $ben --ocr-catalog (Join-Path $ModelRoot 'catalog.lock.json') --model-root $ModelRoot --json (Join-Path $OutputDirectory 'compatibility.json') --require-executable true
    if ($LASTEXITCODE -notin @(0, 3)) { throw 'OCR compatibility asset verification failed.' }

    # Include the known executable baseline and both currently rejected detector profiles.
    $nativeCatalog = [ordered]@{
        root = $baselineRoot
        models = @([ordered]@{ id = 'pp-ocrv4'; task = 'ocr'; format = 'gguf'; files = @($staged | Where-Object { $_.file.EndsWith('.gguf') }) })
    }
    $nativeCatalog.root = Split-Path $baselineRoot
    $nativeCatalogPath = Join-Path $OutputDirectory 'native-catalog.json'
    $nativeCatalog | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 $nativeCatalogPath
    & dotnet $ben --ocr-catalog $nativeCatalogPath --json (Join-Path $OutputDirectory 'native-compatibility.json') --require-executable true
    if ($LASTEXITCODE -ne 3) { throw 'Expected recognition support and detector rejection in native compatibility report.' }
    $native = Get-Content -LiteralPath (Join-Path $OutputDirectory 'native-compatibility.json') -Raw | ConvertFrom-Json
    if (@($native.results[0].attempts | Where-Object loadAndRunSucceeded).Count -ne 1 -or $native.results[0].attempts.Count -ne 3) { throw 'Native OCR capability changed; review the recognition/detection matrix.' }

    foreach ($mode in @('scalar', 'auto')) {
        foreach ($threads in @(1, 2, 4)) {
            foreach ($sessions in @(1, 2)) {
                $report = Join-Path $OutputDirectory "ocr-$mode-t$threads-s$sessions.json"
                $quality = if ($threads -eq 1 -and $sessions -eq 1) { 'full' } else { 'smoke' }
                & dotnet $ben --ocr-model (Join-Path $baselineRoot 'rec-f32.gguf') --fixtures tests/fixtures/real-models/ocr --json $report --iterations $Iterations --warmup $Warmup --threads $threads --sessions $sessions --mode $mode --quality $quality
                if ($LASTEXITCODE -ne 0) { throw "OCR benchmark failed: $report" }
            }
        }
    }
} finally {
    $env:DOTNET_TieredCompilation = $previousTieredCompilation
    Pop-Location
}
