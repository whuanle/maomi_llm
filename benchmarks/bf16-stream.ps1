# Run at the repository root. The old and new versions share the same CpuScheduler.
param(
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1,1000)][int]$Samples = 16,
    [switch]$DecodeGroups,
    [switch]$DecodeOnly
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Select a fresh output directory.' }
$root = (New-Item -Type Directory $Output).FullName
$project = (New-Item -Type Directory "$root/stream").FullName
$package = 'src/Maomi.LLM.Runtime.Translation'
$baseline = '65ee7f2'
foreach ($file in 'Bf16Projection','Bf16ParallelProjection') {
    # Read the pre-rename source and compile it against today's runtime.
    $old = git show "${baseline}:src/Maomi.Runtime.Translation/$file.cs"
    if ($LASTEXITCODE) { throw 'Missing baseline' }
    $old = $old -creplace 'Maomi\.Runtime\b', 'Maomi.LLM.Runtime'
    $old -replace '\bBf16Projection\b','BaseProjection' -replace '\bBf16ParallelProjection\b','PreviousParallel' |
        Set-Content "$project/Previous$file.cs" -Encoding utf8
    Copy-Item "$package/$file.cs" $project
}
Copy-Item 'src/ModelKernels/ParallelProjection.cs' $project
Copy-Item "$PSScriptRoot/bf16-stream.cs" "$project/Program.cs"
$runtime = [Security.SecurityElement]::Escape((Resolve-Path src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj).Path)
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks><ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup><ProjectReference Include="$runtime" /></ItemGroup>
</Project>
"@ | Set-Content "$project/stream.csproj" -Encoding utf8
dotnet build $project -c Release --artifacts-path "$root/build" -p:NuGetAudit=false -o "$root/bin" -v:q
if ($LASTEXITCODE) { throw 'Failed to build BF16 benchmark' }
$previousTier = $env:DOTNET_TieredCompilation
$previousCount = $env:DOTNET_PROCESSOR_COUNT
try {
    $env:DOTNET_TieredCompilation = '0'
    $env:DOTNET_PROCESSOR_COUNT = '6'
    # One logical processor on each chosen performance core of the test i5-13600KF.
    foreach ($n in 1,2,4,6) {
        $mask = @{1=256; 2=320; 4=1360; 6=1365}[$n]
        $extra = @()
        if ($DecodeGroups) { $extra += 'groups' }
        elseif ($DecodeOnly) { $extra += 'decode' }
        dotnet "$root/bin/stream.dll" $n $mask $Samples @extra > "$root/stream-$n.csv"
        if ($LASTEXITCODE) { throw "Benchmark failed at $n workers." }
    }
} finally {
    $env:DOTNET_TieredCompilation = $previousTier
    $env:DOTNET_PROCESSOR_COUNT = $previousCount
}
