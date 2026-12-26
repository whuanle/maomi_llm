[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=0x400
$env:DOTNET_PROCESSOR_COUNT='1'
$env:DOTNET_TieredCompilation=0
$env:MSBUILDDISABLENODEREUSE='1'
Set-Location $PSScriptRoot
python build.py
if ($LASTEXITCODE) {throw "Build failed"}
foreach ($m in @('jevembed-qwen3-0.6b','jevembed-kalm-mini')) {
 foreach ($mode in @('compact','base')) {
  dotnet bin/Release/net11.0/Test.dll $m $mode safe "$m-$mode-2.jsonl"
  if ($LASTEXITCODE) { throw "Probe failed" }
 }
}
