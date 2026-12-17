param(
    [string]$RunnerPath = 'benchmarks/Maomi.LLM.Embedding.Benchmarks/bin/Release/net11.0/Maomi.LLM.Embedding.Benchmarks.dll',
    [string]$ModelRoot = 'G:/models/maomi-bench',
    [string]$Manifest = 'benchmarks/Maomi.LLM.Embedding.Benchmarks/models.json'
)
$ErrorActionPreference = 'Stop'
$runner = (Resolve-Path -LiteralPath $RunnerPath).Path
$root = (Resolve-Path -LiteralPath $ModelRoot).Path
$source = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$temporary = Join-Path ([IO.Path]::GetTempPath()) ('maomi-embedding-cli-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $temporary | Out-Null
$output = Join-Path $temporary 'report.json'
$baseArgs = @('--model-root', $root, '--manifest', (Resolve-Path -LiteralPath $Manifest).Path, '--json', $output, '--validate-only', 'true')
$script:checks = 0
function Reject([string]$Name, [string[]]$Arguments, [string]$Expected) {
    if (Test-Path -LiteralPath $output) { Remove-Item -LiteralPath $output }
    $savedNativePreference = $PSNativeCommandUseErrorActionPreference
    try {
        $PSNativeCommandUseErrorActionPreference = $false
        if ($runner.EndsWith('.dll')) { $message = & dotnet $runner @Arguments 2>&1 | Out-String }
        else { $message = & $runner @Arguments 2>&1 | Out-String }
        $exitCode = $LASTEXITCODE
    }
    finally { $PSNativeCommandUseErrorActionPreference = $savedNativePreference }
    if ($exitCode -ne 2 -or $message -notlike "*$Expected*") {
        throw "$Name failed: exit=$exitCode; expected=$Expected; output=$message"
    }
    if (Test-Path -LiteralPath $output) {
        $report = Get-Content -LiteralPath $output -Raw | ConvertFrom-Json
        if (@($report.models | Where-Object status -eq 'SupportedAndValidated').Count -gt 0) { throw "$Name emitted a success" }
    }
    $script:checks++
    Write-Output "PASS $Name"
}
Reject 'unknown option' ($baseArgs + @('--wat', '1')) 'Unknown option'
Reject 'duplicate option' ($baseArgs + @('--warmup', '1', '--warmup', '2')) 'Duplicate option'
Reject 'missing value' ($baseArgs + @('--sessions')) 'Missing value'
Reject 'missing required root' @('--manifest', $Manifest, '--json', $output) 'Missing --model-root'
foreach ($pair in @(@('--sessions', '0'), @('--sessions', '9'), @('--threads', '0'), @('--warmup', '0'), @('--iterations', '10001'), @('--iterations', '-1'), @('--mode', 'gpu'))) {
    Reject "invalid $($pair -join ' ')" ($baseArgs + $pair) 'Invalid --'
}
Reject 'invalid boolean' ($baseArgs[0..($baseArgs.Length-2)] + 'yes') 'Invalid --validate-only'
$manifestAbsolute = (Resolve-Path -LiteralPath $Manifest).Path
$manifestHash = (Get-FileHash -LiteralPath $manifestAbsolute).Hash
Reject 'output overwrites manifest' @('--model-root', $root, '--manifest', $manifestAbsolute, '--json', $manifestAbsolute) 'JSON output must be outside'
if ((Get-FileHash -LiteralPath $manifestAbsolute).Hash -ne $manifestHash) { throw 'Manifest changed' }
Reject 'output overwrites model' @('--model-root', $root, '--manifest', $manifestAbsolute, '--json', (Join-Path $root $source.models[0].path)) 'JSON output must be outside'
$cases = @(
    @{ Name='wrong SHA'; Change={ param($m) $m.models[0].sha256 = '0' * 64 }; Expected='SHA256 mismatch' },
    @{ Name='wrong length'; Change={ param($m) $m.models[0].bytes = 1 }; Expected='Length mismatch' },
    @{ Name='missing model'; Change={ param($m) $m.models[0].path = 'missing-model.gguf' }; Expected='missing-model.gguf' },
    @{ Name='path traversal'; Change={ param($m) $m.models[0].path = '../model.gguf' }; Expected='traversal' },
    @{ Name='rooted path'; Change={ param($m) $m.models[0].path = 'C:/model.gguf' }; Expected='relative' },
    @{ Name='duplicate ID'; Change={ param($m) $m.models += $m.models[0] }; Expected='Duplicate model id' },
    @{ Name='unknown manifest schema'; Change={ param($m) $m.schemaVersion = 2 }; Expected='Invalid matrix' },
    @{ Name='precision gate range'; Change={ param($m) $m.models[0].minimumF32Cosine = 2 }; Expected='Invalid cosine gate' },
    @{ Name='missing expected error'; Change={ param($m) $m.models[0] = $m.models[3]; $m.models[0].id = 'minilm-l6-v2-f32'; $m.models[0].expectedSupported = $true; $m.models[0].expectedError = $null; $m.models[0].minimumF32Cosine = 0.999 }; Expected='Unexpected Inspect support' },
    @{ Name='unrecognized model error'; Change={ param($m) $m.models[0].expectedError = 'InvalidFormat' }; Expected='Invalid expected support/error' }
)
foreach ($case in $cases) {
    $matrix = $source | ConvertTo-Json -Depth 10 | ConvertFrom-Json
    & $case.Change $matrix
    # Keep only the first case: failures must not depend on unrelated multi-GB assets.
    if ($case.Name -ne 'duplicate ID') { $matrix.models = @($matrix.models[0]) }
    $testManifest = Join-Path $temporary ($case.Name.Replace(' ', '-') + '.json')
    $matrix | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $testManifest -Encoding utf8
    Reject $case.Name @('--model-root', $root, '--manifest', $testManifest, '--json', $output, '--validate-only', 'true') $case.Expected
}
Write-Output "Negative CLI: $script:checks passed; retained test manifests: $temporary"
