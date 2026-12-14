param([string]$BenchmarkDll = (Join-Path $PSScriptRoot '../../artifacts/jevembed-ben-build/bin/Maomi.LLM.JevEmbed.Benchmarks/release/Maomi.LLM.JevEmbed.Benchmarks.dll'))
$ErrorActionPreference = 'Stop'
$BenchmarkDll = [IO.Path]::GetFullPath($BenchmarkDll)
if (!(Test-Path -LiteralPath $BenchmarkDll -PathType Leaf)) { throw "Build benchmark first: $BenchmarkDll" }
$testDirectory = Join-Path ([IO.Path]::GetTempPath()) ('maomi-jevembed-negative-' + [guid]::NewGuid().ToString('N'))
$modelRoot = Join-Path $testDirectory 'models'
$null = New-Item -ItemType Directory -Path $modelRoot -Force
$newOutput = Join-Path $testDirectory 'new.json'
$preservedOutput = Join-Path $testDirectory 'preserved.json'
[IO.File]::WriteAllText($preservedOutput, 'preserve-me')
$baseArgs = @('--model-root', $modelRoot, '--json', $newOutput)
$script:checks = 0
function Reject([string]$Name, [string[]]$Arguments, [string]$Diagnostic) {
    $info = [Diagnostics.ProcessStartInfo]::new('dotnet')
    $info.UseShellExecute = $false; $info.RedirectStandardError = $true; $info.RedirectStandardOutput = $true
    $info.ArgumentList.Add($BenchmarkDll)
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($info)
    $stdout = $process.StandardOutput.ReadToEnd(); $stderr = $process.StandardError.ReadToEnd(); $process.WaitForExit()
    $code = $process.ExitCode; $process.Dispose()
    if ($code -ne 2 -or ($stdout + $stderr) -notmatch $Diagnostic) { throw "$Name failed: code=$code output=$stdout $stderr" }
    if ([IO.File]::ReadAllText($preservedOutput) -ne 'preserve-me') { throw "$Name mutated existing output" }
    $script:checks++; Write-Output "PASS $Name"
}
try {
    Reject 'required-root' @('--json', $newOutput) 'Missing --model-root'
    Reject 'required-json' @('--model-root', $modelRoot) 'Missing --json'
    Reject 'unknown' ($baseArgs + @('--bogus', 'x')) 'Unknown option'
    Reject 'duplicate' ($baseArgs + @('--json', $preservedOutput)) 'Duplicate option'
    Reject 'missing-value' ($baseArgs + @('--mode')) 'Missing value'
    foreach ($entry in @(@('--mode','bad'), @('--profile','none'), @('--validate-only','yes'),
            @('--sessions','0'), @('--sessions','9'), @('--threads','0'), @('--threads','9'),
            @('--warmup','0'), @('--warmup','101'), @('--iterations','0'), @('--iterations','10001'), @('--iterations','1.5'))) {
        Reject ('invalid-' + $entry[0] + '-' + $entry[1]) ($baseArgs + $entry) ('Invalid ' + $entry[0])
    }
    Reject 'existing-output-preserved' @('--model-root', $modelRoot, '--json', $preservedOutput) 'refusing overwrite'
    Reject 'inside-root-output' @('--model-root', $modelRoot, '--json', (Join-Path $modelRoot 'output.json')) 'outside the model root'
    Reject 'output-is-root' @('--model-root', $modelRoot, '--json', $modelRoot) 'outside the model root'
    Reject 'missing-root' @('--model-root', (Join-Path $testDirectory 'missing'), '--json', $newOutput) 'Missing model root'
    Reject 'missing-model' $baseArgs 'Missing model path'
    $missing = Get-Content -LiteralPath $newOutput -Raw | ConvertFrom-Json
    $missingPath = [IO.Path]::GetFullPath((Join-Path $modelRoot 'jevembed-kalm-mini/maomi/jevembed-f32.gguf'))
    if ($missing.status -ne 'Failed' -or $missing.models[0].status -ne 'Failed' -or
        !$missing.models[0].error.Contains($missingPath) -or $missing.models[1].status -ne 'NotRun' -or
        $missing.models[0].workloads.Count -ne 0 -or $missing.models[1].workloads.Count -ne 0) { throw 'Missing model partial report did not preserve exact path/failed/not-run status' }
    Remove-Item -LiteralPath $newOutput -Force
    Reject 'wrong-root-is-file' @('--model-root', $preservedOutput, '--json', $newOutput) 'Missing model root'
    if (Test-Path -LiteralPath $newOutput) { throw 'Parser/path failures created output' }

    if ($IsWindows) {
        $rootJunction = Join-Path $testDirectory 'root-junction'
        $null = New-Item -ItemType Junction -Path $rootJunction -Target $modelRoot
        try { Reject 'reparse-root' @('--model-root', $rootJunction, '--json', $newOutput) 'Reparse path' }
        finally { Remove-Item -LiteralPath $rootJunction -Force }
        $childJunction = Join-Path $modelRoot 'jevembed-kalm-mini'
        $emptyTarget = Join-Path $testDirectory 'child-target'
        $null = New-Item -ItemType Directory -Path $emptyTarget
        $null = New-Item -ItemType Junction -Path $childJunction -Target $emptyTarget
        try { Reject 'reparse-child' ($baseArgs + @('--profile','qwen2')) 'Reparse model path' }
        finally { Remove-Item -LiteralPath $childJunction -Force }
    }

    # Tiny synthetic file reaches length rejection, without hashing/copying any original model.
    $tinyParent = Join-Path $modelRoot 'jevembed-kalm-mini/maomi'
    $null = New-Item -ItemType Directory -Path $tinyParent -Force
    $tinyModel = Join-Path $tinyParent 'jevembed-f32.gguf'
    [IO.File]::WriteAllBytes($tinyModel, [byte[]]@(1,2,3,4))
    Reject 'missing-second-model-before-hash' $baseArgs 'Missing model path'
    $missingSecond = Get-Content -LiteralPath $newOutput -Raw | ConvertFrom-Json
    $missingSecondPath = [IO.Path]::GetFullPath((Join-Path $modelRoot 'jevembed-qwen3-0.6b/maomi/jevembed-f32.gguf'))
    if ($missingSecond.status -ne 'Failed' -or $missingSecond.models[0].status -ne 'NotRun' -or
        $missingSecond.models[1].status -ne 'Failed' -or !$missingSecond.models[1].error.Contains($missingSecondPath) -or
        $null -ne $missingSecond.models[0].verificationMs) { throw 'Missing second model did not fail before hashing the first input' }
    Remove-Item -LiteralPath $newOutput -Force
    Reject 'truncated-model-partial-report' ($baseArgs + @('--profile','qwen2','--validate-only','true')) 'Length mismatch'
    $partial = Get-Content -LiteralPath $newOutput -Raw | ConvertFrom-Json
    if ($partial.status -ne 'Failed' -or $partial.models[0].status -ne 'Failed' -or $partial.models[0].error -notmatch 'Length mismatch') { throw 'Missing partial failure report' }
    if (([IO.File]::ReadAllBytes($tinyModel) -join ',') -ne '1,2,3,4') { throw 'Synthetic input changed' }
    Write-Output "PASS $script:checks negative CLI checks; no original model files read or mutated."
}
finally {
    # This GUID directory was created above. Resolve and check before recursive cleanup.
    $resolvedTest = [IO.Path]::GetFullPath($testDirectory)
    $resolvedTemp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar)
    if (!$resolvedTest.StartsWith($resolvedTemp + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetFileName($resolvedTest) -notmatch '^maomi-jevembed-negative-[0-9a-f]{32}$') { throw 'Unsafe cleanup path' }
    Remove-Item -LiteralPath $resolvedTest -Recurse -Force
}
