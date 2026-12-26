$ErrorActionPreference = 'Stop'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=0x400
$env:DOTNET_PROCESSOR_COUNT='1'
$env:DOTNET_TieredCompilation=0
$env:MSBUILDDISABLENODEREUSE='1'
Set-Location $PSScriptRoot
$py='F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/reference-venv/Scripts/python.exe'
& $py inputs.py
if ($LASTEXITCODE) { throw 'Input selection failed.' }
foreach ($case in @('run','block','compact','simd','repeat')) {
    & "$PSScriptRoot/$case.ps1"
}
& $py report.py
if ($LASTEXITCODE) { throw 'Comparison failed.' }
