# Run from the repository root. Build both translation packages with the same
# scheduler and model code. Substitute only the previous BF16 projection.
param([string]$Output = "artifacts/bf16-pair-$([guid]::NewGuid().ToString('N'))")

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory.' }
$d = (New-Item -ItemType Directory -Path $Output).FullName
$p = (New-Item -ItemType Directory -Path "$d/micro").FullName
$source = 'src/Maomi.LLM.Runtime.Translation/Bf16Projection.cs'
# The historical revision predates the Maomi.LLM prefix.
$old = git show '45e4c44:src/Maomi.Runtime.Translation/Bf16Projection.cs'
if ($LASTEXITCODE) { throw 'The baseline commit is missing.' }
$old = $old -creplace 'Maomi\.Runtime\b', 'Maomi.LLM.Runtime'
# Match the current ProjectColumns signature and segmented rounding policy.
$old = $old -replace 'stride, int count, CancellationToken', 'stride, int count, bool segmented, CancellationToken' `
            -replace 'stride, count, width, ct', 'stride, count, segmented ? 256 : width, ct'
$old | Set-Content "$d/Previous.cs" -Encoding utf8
$old -replace 'class Bf16Projection', 'class BaseProjection' | Set-Content "$p/Base.cs" -Encoding utf8
Copy-Item $source "$p/Bf16Projection.cs"
Copy-Item benchmarks/bf16-projection-paired.cs "$p/Program.cs"
$runtime = [Security.SecurityElement]::Escape((Resolve-Path src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj).Path)
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType><TargetFramework>net11.0</TargetFramework>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks><ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup><ProjectReference Include="$runtime" /></ItemGroup>
</Project>
"@ | Set-Content "$p/micro.csproj" -Encoding utf8
@'
<Project>
  <ItemGroup Condition="'$(MSBuildProjectName)' == 'Maomi.LLM.Runtime.Translation.Plamo' Or '$(MSBuildProjectName)' == 'Maomi.LLM.Runtime.Translation.IndexTranslate'">
    <Compile Remove="../Maomi.LLM.Runtime.Translation/Bf16Projection.cs" />
    <Compile Include="$(MSBuildThisFileDirectory)Previous.cs" Link="Shared/Bf16Projection.cs" />
  </ItemGroup>
</Project>
'@ | Set-Content "$d/previous.targets" -Encoding utf8

function Build-Bf16Comparison([string]$Project, [string[]]$Options) {
    dotnet build $Project -c Release -p:NuGetAudit=false -v:q @Options
    if ($LASTEXITCODE) { throw "Failed to build $Project." }
}
Build-Bf16Comparison $p @('--artifacts-path', "$d/micro-build", '-o', "$d/bin")
Build-Bf16Comparison benchmarks/native-translation-paired.cs @('-p:SelfContained=false', '-p:PublishAot=false', '-o', "$d/paired")
foreach ($family in 'IndexTranslate', 'Plamo') {
    $project = "src/Maomi.LLM.Runtime.Translation.$family"
    Build-Bf16Comparison $project @('-f', 'net11.0', '--artifacts-path', "$d/base-build", "-p:CustomAfterMicrosoftCommonTargets=$d/previous.targets", '-o', "$d/base")
    Build-Bf16Comparison $project @('-f', 'net11.0', '--artifacts-path', "$d/current-build", '-o', "$d/current")
    $file = "Maomi.LLM.Runtime.Translation.$family.dll"
    if ((Get-FileHash "$d/base/$file").Hash -eq (Get-FileHash "$d/current/$file").Hash) {
        throw "No projection difference for $family."
    }
}
Write-Output "Ready in $d"
