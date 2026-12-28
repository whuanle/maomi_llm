param(
    [string]$r = 'G:/embed-r2/platform',
    [string]$lab = 'G:/embed-lab',
    [string]$jev = 'G:/models/maomi-bench',
    [string]$cache = 'G:/.nuget/packages',
    [int]$mask = 0x1400,
    [ValidateSet('all','pack','build','test','avx2','portable','audit')][string]$stage = 'all'
)
$ErrorActionPreference = 'Stop'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = $mask
$env:DOTNET_PROCESSOR_COUNT = '2'
$env:MSBUILDDISABLENODEREUSE = '1'
$env:DOTNET_TieredCompilation = '0'
[void](New-Item -ItemType Directory -Force -Path $r)
if ($stage -in 'pack','all') {
    $version='0.1.5-embedr2.'+[DateTime]::UtcNow.Ticks
    Set-Content "$r/version" $version
    foreach ($suffix in 'Runtime','Runtime.Embedding','Runtime.Embedding.Bert','Runtime.Embedding.MiniLM','Runtime.Embedding.JevEmbed','Runtime.Embedding.Encoders') {
        $name = "Maomi.LLM.$suffix"
        dotnet pack "src/$name" -c Release "-p:MaomiPackageVersion=$version" -p:NuGetAudit=false -p:UseSharedCompilation=false -m:2 --artifacts-path "$r/build" -o "$r/feed" > "$r/$name.log"
        if ($LASTEXITCODE) { Get-Content "$r/$name.log" -Tail 16; throw $name }
        Get-Content "$r/$name.log" -Tail 1
    }
}
$version = Get-Content "$r/version"
$consumer = "$r/consumer"
$common = @('-c','Release','-p:NuGetAudit=false','-p:UseSharedCompilation=false','-m:2',
    '--source',"$r/feed",'--source',$cache,"-p:RestorePackagesPath=$r/isolated")
$inputs = @('benchmarks/Embedding.Cpu/results/indexes.csv',$lab,$jev)
if ($stage -in 'build','all') {
    [void](New-Item -ItemType Directory -Force -Path $consumer)
    Copy-Item "$PSScriptRoot/Consumer.cs.in" "$consumer/Program.cs" -Force
    $refs = 'Bert','MiniLM','Encoders','JevEmbed' | ForEach-Object {
        '<PackageReference Include="Maomi.LLM.Runtime.Embedding.'+$_+'" Version="['+$version+']" />'
    }
    @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <LangVersion>14.0</LangVersion>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>
  <ItemGroup><Compile Include="Program.cs" />$refs</ItemGroup>
</Project>
"@ | Set-Content "$consumer/Consumer.csproj" -Encoding utf8
    dotnet build $consumer @common
    if ($LASTEXITCODE) { throw 'NuGet consumer build failed.' }
    foreach ($tf in 8,9,10,11) {
        $dlls = Get-ChildItem "$consumer/bin/Release/net$tf.0" -Filter 'Maomi.LLM.*.dll'
        if ($dlls.Count -ne 6) { throw "Unexpected consumer DLL count on net$tf.0" }
        foreach ($dll in $dlls) {
            $compiled = "$r/build/bin/$($dll.BaseName)/release_net$tf.0/$($dll.Name)"
            if ((Get-FileHash $dll.FullName).Hash -ne (Get-FileHash $compiled).Hash) { throw $compiled }
        }
    }
}
if ($stage -in 'test','all') {
    foreach ($tf in 8,9,10,11) {
        dotnet "$consumer/bin/Release/net$tf.0/Consumer.dll" @inputs jit > "$r/net$tf.csv"
        if ($LASTEXITCODE -or (Import-Csv "$r/net$tf.csv").Count -ne 51) { throw "JIT net$tf.0" }
        Get-Content "$r/net$tf.csv" -Tail 1
    }
}
foreach ($isa in 'avx2','portable') {
    if ($stage -notin $isa,'all') { continue }
    $opts = @()
    if ($isa -eq 'avx2') { $opts += '-p:IlcInstructionSet=avx2' }
    dotnet publish $consumer @common @opts -f net11.0 -p:TargetFrameworks=net11.0 -r win-x64 -p:PublishAot=true -p:OS=Windows_NT --artifacts-path "$r/$isa-build" -o "$r/$isa"
    if ($LASTEXITCODE) { throw "Native AOT build $isa" }
    & "$r/$isa/Consumer.exe" @inputs $isa > "$r/$isa.csv"
    if ($LASTEXITCODE -or (Import-Csv "$r/$isa.csv").Count -ne 51) { throw "Native AOT test $isa" }
    Get-Content "$r/$isa.csv" -Tail 1
}
if ($stage -in 'all','audit') {
    $sourceHashes = @{}
    foreach ($tf in 8,9,10,11) {
        $pdbs = Get-ChildItem "$r/build/bin/*/release_net$tf.0/*.pdb" -File | Where-Object { $_.Directory.Parent.Name -eq $_.BaseName }
        if ($pdbs.Count -ne 6) { throw "Expected six PDBs in net$tf.0" }
        foreach ($pdb in $pdbs) {
            $file = [IO.File]::OpenRead($pdb.FullName)
            try {
                $provider = [System.Reflection.Metadata.MetadataReaderProvider]::FromPortablePdbStream($file)
                $reader = $provider.GetMetadataReader()
                foreach ($h in $reader.Documents) {
                    $doc = $reader.GetDocument($h)
                    $name = $reader.GetString($doc.Name)
                    if (!$name.StartsWith((Resolve-Path src).Path + '\')) { continue }
                    $expected = [Convert]::ToHexString($reader.GetBlobBytes($doc.Hash))
                    if (!$sourceHashes.ContainsKey($name)) { $sourceHashes[$name] = (Get-FileHash -LiteralPath $name).Hash }
                    if ($sourceHashes[$name] -ne $expected) { throw "Rebuild $($pdb.BaseName) net$tf.0 due to changes in $name" }
                }
                $provider.Dispose()
            } finally { $file.Dispose() }
        }
    }
    if (!$sourceHashes.Count) { throw 'No local source records in PDBs.' }
    $sourceHashes.Keys | Sort-Object | ForEach-Object { "$($sourceHashes[$_])  $([IO.Path]::GetRelativePath((Get-Location).Path, $_).Replace('\','/'))" } | Set-Content "$r/sources.sha256" -Encoding utf8
    Write-Output "Source files verified: $($sourceHashes.Count)"
}
