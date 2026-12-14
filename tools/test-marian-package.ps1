param(
    [string]$OutputRoot = 'artifacts/translation-marian/package-consumer',
    [string]$PackageSource = 'artifacts/translation-marian/packages',
    [string]$ToolchainSource = 'artifacts/module-split/toolchain-feed',
    [string]$ModelRoot = 'G:/models/maomi-bench'
)
$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$version = ([xml](Get-Content -Raw -LiteralPath (Join-Path $workspace 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText
$output = [IO.Path]::GetFullPath((Join-Path $workspace $OutputRoot))
$allowed = Join-Path $workspace 'artifacts'
if (-not $output.StartsWith($allowed + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Consumer output must remain in workspace artifacts.' }
if (Test-Path -LiteralPath $output) { throw 'Choose a new consumer output root to prove a fresh package cache.' }
$feed = [IO.Path]::GetFullPath((Join-Path $workspace $PackageSource))
$toolchain = [IO.Path]::GetFullPath((Join-Path $workspace $ToolchainSource))
$cache = Join-Path $output 'packages'
New-Item -ItemType Directory -Path $output | Out-Null
Copy-Item -LiteralPath (Join-Path $workspace 'global.json') -Destination $output
@'
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Translation.Marian;

if (args.Length != 1) throw new ArgumentException("Pass the model root.");
foreach (string precision in new[] { "f32", "f16", "q8_0" })
{
    string path = Path.Combine(args[0], "opus-mt-en-zh", "gguf", $"maomi-marian-en-zh-{precision}.gguf");
    var core = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 });
    try
    {
        if (core.Inspect(path).Capability.Compute == SupportStatus.Supported) throw new InvalidOperationException("Core implicitly registered a model family.");
        try { using var unexpected = core.Load(path); throw new InvalidOperationException("Empty registry loaded Marian."); }
        catch (EngineException error) when (error.Code == EngineError.UnsupportedArchitecture) { }
        if (core.Budget.ReservedBytes != 0) throw new InvalidOperationException("Core rejection leaked budget.");
    }
    finally { core.CpuScheduler.Dispose(); }

    var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 }, adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
    try
    {
        using (var model = loader.Load(path))
        using (MarianTranslationSession session = model.CreateMarianTranslationSession(new MarianTranslationSessionOptions { MaxNewTokens = 160 }))
        {
            MarianTranslationResult result = session.Run("Hello, world!");
            if (result.Text != "世间之旅" || !result.GeneratedTokenIds.SequenceEqual(new[] { 8, 4402, 2072, 873, 13356, 0 })) throw new InvalidDataException("Independent frozen output mismatch.");
            Console.WriteLine($"PASS Marian package {precision}: {model.Kernels.Mode}; source={result.InputTokenCount}; generated={result.GeneratedTokenCount}; {result.Text}");
        }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0) throw new InvalidOperationException("Unloaded consumer leaked reservations.");
    }
    finally { loader.CpuScheduler.Dispose(); }
}
'@ | Set-Content -LiteralPath (Join-Path $output 'Program.cs') -Encoding utf8
@"
<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework><AssemblyName>Maomi.LLM.Marian.PublicConsumer</AssemblyName><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable><TreatWarningsAsErrors>true</TreatWarningsAsErrors><IsAotCompatible>true</IsAotCompatible><IsPackable>false</IsPackable><RestorePackagesPath>$cache</RestorePackagesPath><IlcPackageVersion>10.0.15</IlcPackageVersion><RuntimeFrameworkVersion Condition="'`$(PublishAot)' == 'true'">10.0.15</RuntimeFrameworkVersion></PropertyGroup><ItemGroup><PackageReference Include="Maomi.LLM.Runtime" Version="$version"/><PackageReference Include="Maomi.LLM.Runtime.Translation.Marian" Version="$version"/></ItemGroup></Project>
"@ | Set-Content -LiteralPath (Join-Path $output 'Consumer.csproj') -Encoding utf8
@"
<configuration><packageSources><clear/><add key="local-packages" value="$feed"/><add key="signed-toolchain" value="$toolchain"/></packageSources></configuration>
"@ | Set-Content -LiteralPath (Join-Path $output 'NuGet.Config') -Encoding utf8
function Checked([scriptblock]$Action) { & $Action; if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
$project = Join-Path $output 'Consumer.csproj'
$config = Join-Path $output 'NuGet.Config'
Checked { dotnet restore $project --configfile $config --packages $cache }
Checked { dotnet build $project -c Release --no-restore -o (Join-Path $output 'jit') }
Checked { dotnet (Join-Path $output 'jit/Maomi.LLM.Marian.PublicConsumer.dll') $ModelRoot }
Checked { dotnet publish $project -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT -p:IlcInstructionSet=x86-64 --configfile $config -o (Join-Path $output 'aot') }
Checked { & (Join-Path $output 'aot/Maomi.LLM.Marian.PublicConsumer.exe') $ModelRoot }
$evidence = foreach ($name in @('Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Translation.Marian')) {
    $filename = "$name.$version.nupkg"
    $published = Join-Path $feed $filename
    $restored = Join-Path $cache "$($name.ToLowerInvariant())/$version/$($filename.ToLowerInvariant())"
    if ((Get-FileHash -LiteralPath $published).Hash -ne (Get-FileHash -LiteralPath $restored).Hash) { throw "Stale package restored: $name" }
    [ordered]@{package=$name;sha256=(Get-FileHash -LiteralPath $published).Hash.ToLowerInvariant();restoredPath=$restored}
}
$evidence | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $output 'binding.json') -Encoding utf8
$assemblies = @(Get-ChildItem -LiteralPath (Join-Path $output 'jit') -Filter 'Maomi*.dll' -File | Select-Object -ExpandProperty Name)
if ($assemblies.Count -ne 3 -or 'Maomi.LLM.Runtime.Translation.dll' -in $assemblies) { throw "Unexpected model assemblies: $assemblies" }
Write-Output "PASS isolated consumer: Core + Marian only; no umbrella/other family assemblies; fresh JIT/AOT package bindings verified."
