param([string]$Platform='G:/embed-r3/bertdev/platform',[string]$Lab='G:/embed-lab',[string]$Work='G:/embed-r3/long-consumer')
$ErrorActionPreference='Stop'
(Get-Process -Id $PID).ProcessorAffinity=0x1500
$env:DOTNET_PROCESSOR_COUNT='3'
$env:DOTNET_TieredCompilation='0'
[void](New-Item -ItemType Directory -Path $Work -Force)
Copy-Item -LiteralPath "$Platform/consumer/Consumer.csproj" -Destination $Work
$code=Get-Content -Raw "$Platform/consumer/Program.cs"
$code=$code.Replace('9 or 16 or 33','63 or 64 or 65 or 127 or 128 or 129 or 511 or 512 or 513').Replace('checkedCount != 3','checkedCount != 9')
Set-Content -LiteralPath "$Work/Program.cs" -Value $code
Import-Csv "$PSScriptRoot/../results/indexes.csv" | Where-Object {$_.model -in 'granite-embedding-small-english-r2','nomic-embed-text-v1.5' -and $_.set -eq 'length'} | ConvertTo-Csv -NoTypeInformation -UseQuotes Never | Set-Content "$Work/inputs.csv"
$common=@('-c','Release','-m:2','-p:UseSharedCompilation=false','-p:NuGetAudit=false','--source',"$Platform/feed",'--source','G:/.nuget/packages',"-p:RestorePackagesPath=$Platform/isolated")
$inputs=@("$Work/inputs.csv",$Lab,'unused')
dotnet publish "$Work/Consumer.csproj" @common -f net11.0 -p:TargetFrameworks=net11.0 -p:IlcInstructionSet=avx2 -p:OS=Windows_NT -p:PublishAot=true -r win-x64 -o "$Work/native" --artifacts-path "$Work/artifacts"
if($LASTEXITCODE){throw 'AOT publish failed'}
& "$Work/native/Consumer.exe" @inputs avx2 > "$Work/avx2.csv"
if($LASTEXITCODE -or (Import-Csv "$Work/avx2.csv").Count -ne 18){throw 'AOT long inputs'}
dotnet build "$Work/Consumer.csproj" @common
if($LASTEXITCODE){throw 'JIT build failed'}
$rows=Import-Csv "$Work/avx2.csv"
foreach($tf in 8,9,10,11){
    dotnet "$Work/bin/Release/net$tf.0/Consumer.dll" @inputs jit > "$Work/net$tf.csv"
    if($LASTEXITCODE -or (Import-Csv "$Work/net$tf.csv").Count -ne 18){throw "JIT long inputs $tf"}
    $rows+=Import-Csv "$Work/net$tf.csv"
}
$rows | Export-Csv -NoTypeInformation "$PSScriptRoot/long-consumer.csv"
$rows | Measure-Object -Property maxAbs -Maximum

