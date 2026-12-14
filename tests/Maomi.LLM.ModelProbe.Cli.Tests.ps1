# Run after a Release build; pass the published .exe to exercise NativeAOT.
[CmdletBinding()]
param(
    [string] $ProbePath = (Join-Path $PSScriptRoot '../tools/Maomi.LLM.ModelProbe/bin/Release/net10.0/Maomi.LLM.ModelProbe.dll')
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$probeFullPath = (Resolve-Path -LiteralPath $ProbePath).Path
$probeModelPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'fixtures/jev/ebpf_jev_model.bin')).Path
$probeFixtureJson = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'fixtures/jev/parity_vectors.json')
$probeTemporaryPath = Join-Path ([IO.Path]::GetTempPath()) ('maomi-malformed-' + [guid]::NewGuid().ToString('N') + '.json')
$probeCases = @(
    @{ Name = 'null row'; Mutate = { param($rows) $rows[0] = $null }; Error = 'Invalid fixture row: expected object' }
    @{ Name = 'number row'; Mutate = { param($rows) $rows[0] = 42 }; Error = 'Invalid fixture row: expected object' }
    @{ Name = 'string array element'; Mutate = { param($rows) $rows[0].x[0] = 'invalid' }; Error = 'Invalid fixture value: x' }
    @{ Name = 'null array element'; Mutate = { param($rows) $rows[0].x[0] = $null }; Error = 'Invalid fixture value: x' }
    @{ Name = 'number name'; Mutate = { param($rows) $rows[0].name = 42 }; Error = 'Missing fixture name' }
)

try {
    foreach ($probeCase in $probeCases) {
        $probeRows = ConvertFrom-Json -InputObject $probeFixtureJson -AsHashtable
        & $probeCase.Mutate $probeRows
        $probeJson = ConvertTo-Json -InputObject $probeRows -Depth 16 -Compress
        [IO.File]::WriteAllText($probeTemporaryPath, $probeJson)
        $probeArguments = @('verify-jev', $probeModelPath, $probeTemporaryPath)
        $probeOutput = if ([IO.Path]::GetExtension($probeFullPath) -eq '.dll') {
            & dotnet $probeFullPath @probeArguments 2>&1
        } else {
            & $probeFullPath @probeArguments 2>&1
        }
        $probeExit = $LASTEXITCODE
        $probeText = ($probeOutput | ForEach-Object { $_.ToString() }) -join "`n"
        if ($probeExit -ne 1 -or $probeText.Trim() -cne ('ERROR: ' + $probeCase.Error)) {
            throw "Malformed fixture '$($probeCase.Name)' failed: exit=$probeExit output=$probeText"
        }
        Write-Output "PASS: $($probeCase.Name) (exit=1, one explicit error)"
    }
    Write-Output "Malformed fixture CLI: $($probeCases.Count)/$($probeCases.Count) PASS"
} finally {
    Remove-Item -LiteralPath $probeTemporaryPath -ErrorAction SilentlyContinue
}
