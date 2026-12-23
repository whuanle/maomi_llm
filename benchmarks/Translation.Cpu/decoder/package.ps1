[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Models,
    [string]$PackageSource,
    [long]$Mask = 786432
)
$ErrorActionPreference = 'Stop'
if (Test-Path $Output) { throw "Choose a new consumer directory: $Output" }
$directory = New-Item -Path $Output -ItemType Directory
$root = Resolve-Path "$PSScriptRoot/../../.."
$version = '0.1.5-decoder-local'
if ($PackageSource) {
    $feed = (Resolve-Path -LiteralPath $PackageSource).Path
}
else {
    $feed = New-Item -Path "$directory/feed" -ItemType Directory
    foreach ($name in 'Maomi.LLM.Runtime','Maomi.LLM.Runtime.Translation.Plamo','Maomi.LLM.Runtime.Translation.Hunyuan','Maomi.LLM.Runtime.Translation.IndexTranslate') {
        dotnet pack "$root/src/$name" -c Release --artifacts-path "$directory/build" -p:MaomiPackageVersion=$version -p:NuGetAudit=false -v:q -o $feed
        if ($LASTEXITCODE) { throw "Packaging failed for $name" }
    }
}
$consumer = New-Item -Path "$directory/consumer" -ItemType Directory
@'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks>
    <LangVersion>14</LangVersion>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <UseAppHost>false</UseAppHost>
    <CheckEolTargetFramework>false</CheckEolTargetFramework>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Maomi.LLM.Runtime.Translation.Plamo" Version="0.1.5-decoder-local" />
    <PackageReference Include="Maomi.LLM.Runtime.Translation.Hunyuan" Version="0.1.5-decoder-local" />
    <PackageReference Include="Maomi.LLM.Runtime.Translation.IndexTranslate" Version="0.1.5-decoder-local" />
  </ItemGroup>
</Project>
'@ | Set-Content "$consumer/Consumer.csproj" -Encoding utf8NoBOM
@'
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

var families = new (string Folder, ModelAdapter Adapter, Func<LoadedModel,string,int> Count)[]
{
    ("plamo-3-translate-0.8b", PlamoTranslationRuntime.Adapter, (m,s) => m.CountPlamoInputTokens(new(s))),
    ("hy-mt3-1.8b", HunyuanTranslationRuntime.Adapter, (m,s) => m.CountHunyuanInputTokens(new(s))),
    ("index-translate-2b", IndexTranslateRuntime.Adapter, (m,s) => m.CountIndexTranslateInputTokens(new(s)))
};
foreach (var entry in families)
{
    var loader = new ModelLoader(new() { MaxCpuConcurrency = 2, MaxControlledBytes = 8L << 30 },
        adapters: new ModelAdapterRegistry(entry.Adapter));
    using var scheduler = loader.CpuScheduler;
    using (var model = loader.Load(Path.Combine(args[0], entry.Folder, "model.safetensors")))
    {
        const string text = "Save changes?";
        int actual = entry.Count(model, text);
        int lower = 1, upper = 550;
        string Repeated(int n) => string.Join(" ", Enumerable.Repeat("test", n));
        while (lower + 1 < upper)
        {
            int n = (lower + upper) / 2;
            try { entry.Count(model, Repeated(n)); lower = n; }
            catch (Exception e) when (e is ArgumentException or EngineException) { upper = n; }
        }
        if (entry.Count(model, Repeated(lower)) != 512)
            throw new InvalidDataException("Failed to reach the exact prompt boundary.");
        if (Environment.Version.Major == 11)
        {
            int result;
            switch (entry.Folder)
            {
                case "plamo-3-translate-0.8b":
                    using (var session = model.CreatePlamoTranslationSession(new() { MaxNewTokens = 1 }))
                        result = session.Run(new(text)).InputTokenCount;
                    break;
                case "hy-mt3-1.8b":
                    using (var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 1 }))
                        result = session.Run(new(text)).InputTokenCount;
                    break;
                default:
                    using (var session = model.CreateIndexTranslateTranslationSession(new() { MaxNewTokens = 1 }))
                        result = session.Run(new(text)).InputTokenCount;
                    break;
            }
            if (result != actual) throw new InvalidDataException("Count changed at inference.");
        }
        Console.WriteLine($"PASS {Environment.Version} {entry.Folder}: prompt={actual}, 512 at {lower}, rejected at {upper}");
    }
    if (loader.Budget.ReservedBytes != 0) throw new InvalidDataException("Residual reservation.");
}
'@ | Set-Content "$consumer/Program.cs" -Encoding utf8NoBOM
$frameworks = (dotnet nuget locals global-packages --list --force-english-output) -replace '^global-packages: ', ''
dotnet restore "$consumer/Consumer.csproj" --source $feed --source $frameworks --packages "$directory/cache" -p:NuGetAudit=false -v:q
if ($LASTEXITCODE) { throw 'Consumer restore failed' }
dotnet build "$consumer/Consumer.csproj" --no-restore -c Release -v:q
if ($LASTEXITCODE) { throw 'Consumer build failed' }
foreach ($package in Get-ChildItem -LiteralPath $feed -Filter "*.nupkg") {
    $restored = Get-ChildItem -LiteralPath "$directory/cache" -Recurse -File -Filter $package.Name
    if (@($restored).Count -ne 1 -or (Get-FileHash -LiteralPath $restored.FullName).Hash -ne (Get-FileHash -LiteralPath $package.FullName).Hash) {
        throw "Restored package does not match the local feed: $($package.Name)"
    }
    Write-Output "PASS restored $($package.Name) $((Get-FileHash -LiteralPath $restored.FullName).Hash)"
}
$runner = Get-Process -Id $PID
$originalMask = $runner.ProcessorAffinity
try {
    $runner.ProcessorAffinity = $Mask
    foreach ($version in '11.0','10.0','9.0','8.0') {
        dotnet "$consumer/bin/Release/net$version/Consumer.dll" $Models
        if ($LASTEXITCODE) { throw "Consumer failed on .NET $version" }
    }
}
finally {
    $runner.ProcessorAffinity = $originalMask
}
