param([string]$Lab="G:/embed-lab",[string]$Docs="F:/workspace/maomi-docs/docs/zh/maomi_runtime/examples")
$ErrorActionPreference='Stop'
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=0xC0000
$env:DOTNET_PROCESSOR_COUNT='2'
$env:MSBUILDDISABLENODEREUSE='1'
$packages='Runtime','Runtime.Embedding','Runtime.Embedding.Bert','Runtime.Embedding.MiniLM','Runtime.Embedding.Encoders','Runtime.Embedding.JevEmbed','Models','Runtime.BM25'
$ver='0.1.5-embedlocal.'+[DateTime]::UtcNow.Ticks
foreach($name in $packages){
    dotnet pack "../../src/Maomi.LLM.$name" -c Release -p:MaomiPackageVersion=$ver -p:NuGetAudit=false -p:UseSharedCompilation=false -m:1 -o "$Lab/packages"
    if($LASTEXITCODE){throw "Failed pack $name"}
}
$refs=$packages | ForEach-Object { '<PackageReference Include="Maomi.LLM.'+$_+'" Version="'+$ver+'" />' }
foreach($demo in 'EmbeddingDemo','HybridSearch'){
    $dir="$Lab/$demo"
    New-Item -Type Directory -Force $dir | Out-Null
    Copy-Item "$Docs/$demo.cs" "$dir/Program.cs" -Force
    @"
<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup><OutputType>Exe</OutputType><TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable><LangVersion>14</LangVersion></PropertyGroup>
<ItemGroup>$refs</ItemGroup>
</Project>
"@ | Set-Content "$dir/$demo.csproj"
    dotnet build $dir -c Release --source "$Lab/packages" --source "G:/.nuget/packages" -p:NuGetAudit=false -p:UseSharedCompilation=false -p:RestorePackagesPath="$Lab/isolated" -m:1
    if($LASTEXITCODE){throw "Failed consumer $demo"}
    Push-Location $Lab
    try {
        if($demo -eq 'EmbeddingDemo'){
            foreach($tf in 8,9,10,11){
                foreach($mode in 'similarity','search','batch','cross'){
                    dotnet "$dir/bin/Release/net$tf.0/$demo.dll" $mode --offline
                    if($LASTEXITCODE){throw "$tf $mode"}
                }
            }
            dotnet "$dir/bin/Release/net11.0/$demo.dll" eval --offline
        } else {
            foreach($tf in 8,9,10,11){
                dotnet "$dir/bin/Release/net$tf.0/$demo.dll" --eval --offline
                if($LASTEXITCODE){throw "$tf hybrid"}
            }
        }
        if($LASTEXITCODE){throw "$demo eval"}
    }finally{Pop-Location}
}
