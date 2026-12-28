param([string]$Work='G:/embed-r3/examples',[string]$Docs='F:/workspace/maomi-docs/docs',[string]$Lab='G:/embed-lab')
$ErrorActionPreference='Stop'
(Get-Process -Id $PID).ProcessorAffinity=0x100
$env:DOTNET_PROCESSOR_COUNT='1'
$env:DOTNET_TieredCompilation='0'
$root=(Resolve-Path "$PSScriptRoot/../../../src").Path
[void](New-Item -ItemType Directory -Force -Path $Work)
if (!(Test-Path "$Work/models")) {
    [void](New-Item -ItemType Junction -Path "$Work/models" -Target "$Lab/models")
}
$refs=foreach($suffix in 'Models','Runtime','Runtime.Embedding','Runtime.Embedding.Bert','Runtime.Embedding.MiniLM','Runtime.Embedding.Encoders','Runtime.Embedding.JevEmbed','Runtime.BM25') {
    $name="Maomi.LLM.$suffix"
    "<ProjectReference Include=""$root/$name/$name.csproj"" />"
}
Push-Location $Work
try {
    foreach ($example in 'EmbeddingDemo','HybridSearch') {
        [void](New-Item -ItemType Directory -Force -Path $example)
        Copy-Item -LiteralPath "$Docs/zh/maomi_runtime/examples/$example.cs" -Destination "$example/Program.cs"
        "<Project Sdk=""Microsoft.NET.Sdk""><PropertyGroup><TargetFramework>net11.0</TargetFramework><OutputType>Exe</OutputType><Nullable>enable</Nullable><ImplicitUsings>enable</ImplicitUsings></PropertyGroup><ItemGroup>$refs</ItemGroup></Project>" | Set-Content "$example/$example.csproj"
        dotnet build "$example/$example.csproj" -c Release --artifacts-path "$Work/artifacts" -o "$Work/$example/release-out" -p:NuGetAudit=false -m:1
        if ($LASTEXITCODE) {throw "Cannot build $example"}
        $mode=if ($example -eq 'EmbeddingDemo') {'eval'} else {'--eval'}
        dotnet "$Work/$example/release-out/$example.dll" --offline $mode
        if ($LASTEXITCODE) {throw "Failed $example"}
    }
    python "$PSScriptRoot/../examples-check/check.py" $Work $Docs
    if ($LASTEXITCODE) {throw "Score check failed"}
} finally {Pop-Location}
