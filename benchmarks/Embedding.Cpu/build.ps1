param([string]$Base="G:/maomi-embedding-base",[string]$Lab="G:/embed-lab")
$ErrorActionPreference="Stop"
function Build-Checked([string[]]$BuildArgs){
  dotnet build @BuildArgs -c Release -p:NuGetAudit=false -m:3
  if ($LASTEXITCODE){throw "Build failed"}
}
Build-Checked @("-p:Tree=$Base","-o","$Lab/base")
Build-Checked @("-p:Candidate=true","-o","$Lab/fast")
Build-Checked @("$Base/src/Maomi.LLM.Web")
Build-Checked @("../../src/Maomi.LLM.Web")
New-Item -Type Directory -Force "$Lab/default" | Out-Null
Copy-Item "$Lab/fast/*" "$Lab/default" -Recurse -Force
Get-ChildItem "$Lab/base","$Lab/fast","$Base/src/Maomi.LLM.Web/bin/Release/net11.0","../../src/Maomi.LLM.Web/bin/Release/net11.0" -File -Filter '*.dll' |
  Where-Object {$_.Name -match 'Embedding|Maomi.LLM.Web|^Maomi.LLM.Runtime.dll'} |
  Get-FileHash | Export-Csv results/build.csv
dotnet --info > results/dotnet.txt
