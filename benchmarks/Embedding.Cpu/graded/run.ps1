param([string]$Lab = 'G:/embed-lab')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$work = Join-Path $Lab 'nfc-graded'
New-Item -ItemType Directory -Force $work | Out-Null
$archive = Join-Path $work 'nfcorpus.zip'
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip' -OutFile $archive
}
$env:DOTNET_PROCESSOR_COUNT = '1'
if ($IsWindows) { (Get-Process -Id $PID).ProcessorAffinity = 0x100 }
foreach ($version in 'base','fast') {
    dotnet build Graded.csproj -c Release -m:1 -p:NuGetAudit=false -p:UseSharedCompilation=false "-p:Lab=$Lab" "-p:BuildFlavor=$version" -o "$work/$version"
    if ($LASTEXITCODE) { throw "Build failed for $version" }
}
python graded.py $Lab
if ($LASTEXITCODE) { throw "NFCorpus validation failed" }
