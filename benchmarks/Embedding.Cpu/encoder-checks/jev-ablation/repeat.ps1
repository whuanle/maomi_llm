[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=0x400
$env:DOTNET_PROCESSOR_COUNT='1'
$env:DOTNET_TieredCompilation=0
Set-Location $PSScriptRoot
$m='jevembed-qwen3-0.6b'
foreach ($case in @('packed-4','base-4','base-5','packed-5')) {
  $mode=$case.Split('-')[0]
  dotnet bin/Release/net11.0/Test.dll $m $mode safe "$m-$case.jsonl"
  if($LASTEXITCODE) {throw "Probe failed"}
}
