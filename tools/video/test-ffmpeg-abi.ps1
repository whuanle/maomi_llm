param(
    [ValidateSet("Debug", "Release")]
    [string] $Configuration = "Release"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Get-VisualStudioWhere
{
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio/Installer/vswhere.exe"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio/Installer/vswhere.exe")
    )
    foreach ($candidate in $candidates | Select-Object -Unique)
    {
        if (Test-Path -LiteralPath $candidate -PathType Leaf)
        {
            return $candidate
        }
    }
    return $null
}

function Get-VisualStudioInstallation
{
    param([string] $VsWhere)

    if ([string]::IsNullOrWhiteSpace($VsWhere))
    {
        return $null
    }
    $path = & $VsWhere -latest -products '*' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($path))
    {
        return $null
    }
    return [string]$path
}

function Get-Dumpbin
{
    param(
        [string] $VsWhere,
        [string] $Installation
    )

    if (-not [string]::IsNullOrWhiteSpace($VsWhere))
    {
        $candidates = @(& $VsWhere -latest -products '*' `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe')
        $candidate = $candidates |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            Sort-Object |
            Select-Object -Last 1
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf))
        {
            return [string]$candidate
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($Installation))
    {
        $candidate = Get-ChildItem `
            -LiteralPath (Join-Path $Installation 'VC/Tools/MSVC') `
            -Recurse -File -Filter dumpbin.exe -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '[\\/]Hostx64[\\/]x64[\\/]dumpbin\.exe$' } |
            Sort-Object FullName |
            Select-Object -Last 1
        if ($candidate)
        {
            return $candidate.FullName
        }
    }
    return $null
}

function Get-VisualStudioGenerator
{
    param(
        [string] $VsWhere,
        [string] $Installation
    )

    if ([string]::IsNullOrWhiteSpace($Installation))
    {
        return $null
    }
    $version = & $VsWhere -latest -products '*' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationVersion
    $help = & cmake --help
    if ($LASTEXITCODE -ne 0)
    {
        throw "CMake help failed."
    }
    $major = ([string]$version).Split('.')[0]
    $generator = switch ($major)
    {
        '18' { 'Visual Studio 18 2026' }
        '17' { 'Visual Studio 17 2022' }
        '16' { 'Visual Studio 16 2019' }
        default { $null }
    }
    if ($generator -and
        @($help | Where-Object { $_ -match [regex]::Escape($generator) }).Count -gt 0)
    {
        return $generator
    }
    return $null
}

function Get-NativeArtifact
{
    param(
        [string] $BuildRoot,
        [string] $FileName,
        [string] $Configuration
    )

    $matches = @(Get-ChildItem -Path $BuildRoot -Recurse -File -Filter $FileName)
    $exact = @($matches | Where-Object {
            $_.FullName -match "[\\/]$Configuration[\\/]$([regex]::Escape($FileName))$"
        })
    if ($exact.Count -eq 1)
    {
        return $exact[0].FullName
    }
    if ($matches.Count -eq 1)
    {
        return $matches[0].FullName
    }
    throw "Expected one $FileName under $BuildRoot; found $($matches.Count)."
}

function Invoke-ManagedAbiTest
{
    param(
        [string] $RepositoryRoot,
        [string] $Configuration,
        [string] $TestProject,
        [string] $BuildRoot
    )

    $testAssembly = Join-Path $RepositoryRoot `
        "tests/Maomi.LLM.Video.Tests/bin/$Configuration/net11.0/Maomi.LLM.Video.Tests.dll"
    if (-not (Test-Path -LiteralPath $testAssembly -PathType Leaf))
    {
        throw "Managed ABI test assembly was not produced: $testAssembly"
    }

    $programPath = Join-Path $RepositoryRoot `
        'tests/Maomi.LLM.Video.Tests/Program.cs'
    $program = Get-Content -LiteralPath $programPath -Raw
    if ($program.Contains('FfmpegAbiTests.Run()') -and
        $program.Contains('"--abi"'))
    {
        Write-Host 'Running centrally dispatched --abi route.'
        dotnet run --project $TestProject -c $Configuration --no-build -- --abi
        if ($LASTEXITCODE -ne 0)
        {
            throw "dotnet --abi route failed."
        }
        return
    }

    $runnerRoot = Join-Path $BuildRoot 'managed-runner'
    New-Item -ItemType Directory -Force -Path $runnerRoot | Out-Null
    $runnerProject = Join-Path $runnerRoot 'FfmpegAbiRunner.csproj'
    $runnerProgram = Join-Path $runnerRoot 'Program.cs'
    @'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <IsAotCompatible>false</IsAotCompatible>
  </PropertyGroup>
</Project>
'@ | Set-Content -LiteralPath $runnerProject -Encoding UTF8
    @'
using System.Reflection;
using System.Runtime.ExceptionServices;

if (args is not [var assemblyArgument])
    throw new ArgumentException("Expected one test assembly path.");

Assembly assembly = Assembly.LoadFrom(Path.GetFullPath(assemblyArgument));
Type testType = assembly.GetType("FfmpegAbiTests", throwOnError: true)!;
MethodInfo run = testType.GetMethod(
    "Run", BindingFlags.Static | BindingFlags.Public) ??
    throw new MissingMethodException("FfmpegAbiTests.Run");
try
{
    run.Invoke(null, null);
}
catch (TargetInvocationException error) when (error.InnerException is not null)
{
    ExceptionDispatchInfo.Capture(error.InnerException).Throw();
    throw;
}
'@ | Set-Content -LiteralPath $runnerProgram -Encoding UTF8

    Write-Host 'Running temporary ABI runner while central --abi dispatch is pending.'
    dotnet run --project $runnerProject -c $Configuration -- $testAssembly
    if ($LASTEXITCODE -ne 0)
    {
        throw "Managed ABI runner failed."
    }
}

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$nativeRoot = Join-Path $repositoryRoot `
    'src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/native'
$testProject = Join-Path $repositoryRoot `
    'tests/Maomi.LLM.Video.Tests/Maomi.LLM.Video.Tests.csproj'
$baseBuildRoot = Join-Path $repositoryRoot 'artifacts/ffmpeg-abi'

dotnet build $testProject -c $Configuration --nologo
if ($LASTEXITCODE -ne 0)
{
    throw "Managed ABI contract build failed."
}

$vsWhere = Get-VisualStudioWhere
$vsInstallation = Get-VisualStudioInstallation -VsWhere $vsWhere
$dumpbin = Get-Dumpbin -VsWhere $vsWhere -Installation $vsInstallation
$generator = Get-VisualStudioGenerator `
    -VsWhere $vsWhere -Installation $vsInstallation
$toolchainBlocker = $null

$generatorArguments = @()
if ($generator -and $dumpbin)
{
    $buildRoot = Join-Path $baseBuildRoot 'msvc'
    $generatorArguments = @('-G', $generator, '-A', 'x64')
}
else
{
    $buildRoot = Join-Path $baseBuildRoot 'mingw'
    if (-not (Get-Command gcc -ErrorAction SilentlyContinue) -or
        -not (Get-Command mingw32-make -ErrorAction SilentlyContinue))
    {
        throw 'MSVC/dumpbin is unavailable and the MinGW fallback is incomplete.'
    }
    $generatorArguments = @(
        '-G', 'MinGW Makefiles',
        "-DCMAKE_BUILD_TYPE=$Configuration"
    )
    $toolchainBlocker =
        'Exact PE export validation is blocked: vswhere/VsDevCmd did not locate ' +
        'Hostx64\x64\dumpbin.exe; MinGW will validate layouts and runtime behavior only.'
}
$configureArguments = @('-S', $nativeRoot, '-B', $buildRoot) + $generatorArguments

$configureOutput = & cmake @configureArguments 2>&1
$configureOutput | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0)
{
    throw 'Native CMake configure failed.'
}

$buildOutput = & cmake --build $buildRoot --config $Configuration --parallel 2>&1
$buildOutput | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0)
{
    throw 'Native Release build failed.'
}
$compilerWarnings = @($buildOutput | Where-Object {
        $_ -match '(?i)(^|\s)warning C\d+|:\s*warning\s+C\d+'
    })
if ($compilerWarnings.Count -ne 0)
{
    throw "Native build emitted $($compilerWarnings.Count) compiler warning(s)."
}

$mainDll = Get-NativeArtifact `
    -BuildRoot $buildRoot -FileName 'maomi_ffmpeg.dll' `
    -Configuration $Configuration
$probeDll = Get-NativeArtifact `
    -BuildRoot $buildRoot -FileName 'maomi_ffmpeg_layout_probe.dll' `
    -Configuration $Configuration

$originalPath = $env:PATH
try
{
    $env:PATH = (Split-Path $mainDll -Parent) + ';' +
        (Split-Path $probeDll -Parent) + ';' + $originalPath
    Invoke-ManagedAbiTest `
        -RepositoryRoot $repositoryRoot `
        -Configuration $Configuration `
        -TestProject $testProject `
        -BuildRoot $buildRoot
}
finally
{
    $env:PATH = $originalPath
}

if ($toolchainBlocker)
{
    throw $toolchainBlocker
}

$dumpbinOutput = & $dumpbin /NOLOGO /EXPORTS $mainDll 2>&1
$dumpbinOutput | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0)
{
    throw 'dumpbin export inspection failed.'
}
$actualExports = @()
foreach ($line in $dumpbinOutput)
{
    if ($line -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$')
    {
        $actualExports += $Matches[1]
    }
}
$actualExports = @($actualExports | Sort-Object -Unique)
$expectedExports = @(
    'mff_cancel',
    'mff_close',
    'mff_create',
    'mff_destroy',
    'mff_get_build_info',
    'mff_last_error',
    'mff_open_file',
    'mff_open_rtsp',
    'mff_read_rgb24'
) | Sort-Object
$differences = @(Compare-Object -ReferenceObject $expectedExports `
        -DifferenceObject $actualExports)
if ($differences.Count -ne 0 -or $actualExports.Count -ne 9)
{
    throw ('Unexpected maomi_ffmpeg.dll exports. ' +
        'Expected: ' + ($expectedExports -join ', ') + '. Actual: ' +
        ($actualExports -join ', ') + '.')
}
Write-Host ('PASS dumpbin exact exports: ' + ($actualExports -join ', '))
Write-Host 'PASS FFmpeg ABI v1 validation.'
