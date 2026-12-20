param(
    [string]$OutputRoot = ('artifacts/yolo-onnxruntime-package/' + [guid]::NewGuid().ToString('N')),
    [string]$PlatformSource = 'https://api.nuget.org/v3/index.json',
    [string]$Version
)
$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
if (!$Version) {
    $Version = ([xml](Get-Content -Raw -LiteralPath (Join-Path $workspace 'Directory.Build.props'))).Project.PropertyGroup.MaomiPackageVersion.InnerText
    if (!$Version) { throw 'MaomiPackageVersion is missing.' }
}
$allowed = [IO.Path]::GetFullPath((Join-Path $workspace 'artifacts')) + [IO.Path]::DirectorySeparatorChar
$root = [IO.Path]::GetFullPath((Join-Path $workspace $OutputRoot))
if (-not $root.StartsWith($allowed, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Consumer output must remain under workspace artifacts.'
}
if (Test-Path -LiteralPath $root) { throw 'Choose a fresh consumer output root.' }
$fixtureSource = Join-Path $workspace 'tests/Maomi.LLM.Yolo.Tests/fixtures/yolo_session_fixed.onnx'
if (-not (Test-Path -LiteralPath $fixtureSource)) { throw 'Tracked YOLO ONNX Runtime fixture is missing.' }
$feed = Join-Path $root 'feed'
$cache = Join-Path $root 'fresh-nuget'
$httpCache = Join-Path $root 'fresh-http-cache'
$consumer = Join-Path $root 'consumer'
$fixture = Join-Path $root 'fixture'
$marker = Join-Path $root 'release.json'
New-Item -ItemType Directory -Path $consumer, $fixture | Out-Null
Copy-Item -LiteralPath (Join-Path $workspace 'global.json') -Destination (Join-Path $root 'global.json')
'<Project />' | Set-Content -LiteralPath (Join-Path $consumer 'Directory.Build.props') -Encoding utf8
'<Project />' | Set-Content -LiteralPath (Join-Path $consumer 'Directory.Build.targets') -Encoding utf8

function Checked([scriptblock]$Action) {
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" }
}

Checked {
    & (Join-Path $workspace 'tools/pack-runtime-modules.ps1') `
        -OutputPath $feed -Version $Version `
        -ModuleIds 'Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime'
}

$packageIds = @(
    'Maomi.LLM.Runtime',
    'Maomi.LLM.Runtime.Onnx',
    'Maomi.LLM.Runtime.Vision.Yolo',
    'Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime'
)
$packages = @(Get-ChildItem -LiteralPath $feed -Filter '*.nupkg' -File)
if ($packages.Count -ne $packageIds.Count) {
    throw "Expected only $($packageIds.Count) internal packages, found $($packages.Count)."
}
foreach ($packageId in $packageIds) {
    $package = Join-Path $feed "$packageId.$Version.nupkg"
    if (-not (Test-Path -LiteralPath $package)) { throw "Packed package is missing: $packageId $Version" }
}

$modelPath = Join-Path $fixture 'tiny.onnx'
Copy-Item -LiteralPath $fixtureSource -Destination $modelPath
$modelInfo = Get-Item -LiteralPath $modelPath
$modelHash = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
$metadata = [ordered]@{
    schema = 'maomi-yolo-onnx-export-v1'
    task = 'detect'
    names = @('person', 'car')
    onnx = [ordered]@{
        name = 'tiny.onnx'
        bytes = $modelInfo.Length
        sha256 = $modelHash
        inputs = @([ordered]@{
            name = 'x'
            shape = @(1, 3, 640, 640)
            elem_type = 1
            data_type = 'FLOAT'
        })
        outputs = @([ordered]@{
            name = 'y'
            shape = @(1, 6, 2)
            elem_type = 1
            data_type = 'FLOAT'
        })
        opsets = @([ordered]@{
            domain = ''
            version = 17
        })
    }
    export = [ordered]@{
        format = 'onnx'
        imgsz = @(640, 640)
        opset = 17
        dynamic = $false
        half = $false
        end2end = $false
        nms = $false
        precision = 'fp32'
    }
}
$metadata | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $fixture 'meta.json') -Encoding utf8
@('person', 'car') | Set-Content -LiteralPath (Join-Path $fixture 'labels.txt') -Encoding utf8

@'
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

if (args.Length != 2) throw new ArgumentException("Pass the fixture directory and release marker path.");
string fixtureDirectory = args[0];
string markerPath = args[1];
byte[] pixels = new byte[100 * 50 * 3];

YoloModel model = YoloOnnxRuntime.Load(fixtureDirectory, new() { MaxSessions = 1 });
YoloSession? session = null;
bool modelDisposed = false;
bool sessionDisposed = false;
try
{
    session = model.CreateSession();
    var image = new YoloImage(pixels, 100, 50, 100 * 3);
    CheckBoxes(session.Detect(in image));

    model.Dispose();
    modelDisposed = true;
    ExpectObjectDisposed(() => model.CreateSession(), "Closed model refused a replacement session.");

    CheckBoxes(session.Detect(in image));
    session.Dispose();
    sessionDisposed = true;
    ExpectObjectDisposed(() =>
    {
        var disposedImage = new YoloImage(pixels, 100, 50, 100 * 3);
        return session.Detect(in disposedImage);
    }, "Final session disposal closed the public session.");
}
finally
{
    if (!sessionDisposed) session?.Dispose();
    if (!modelDisposed) model.Dispose();
}

var evidence = new
{
    package = "Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime",
    modelClosedWithLiveSession = true,
    finalSessionDisposed = true,
    processId = Environment.ProcessId,
    releaseBoundary = "process-exit"
};
File.WriteAllText(markerPath, JsonSerializer.Serialize(evidence));
Console.WriteLine("PASS isolated Yolo.OnnxRuntime package consumer: detections and final process release boundary.");

static void CheckBoxes(YoloBox[] boxes)
{
    if (boxes.Length != 2) throw new InvalidOperationException("Expected exactly two detections.");
    CheckBox(boxes[0], 0, 0, 10, 5, 0, "person", 0.9f);
    CheckBox(boxes[1], 40, 20, 20, 10, 1, "car", 0.8f);
}

static void CheckBox(YoloBox box, float x, float y, float width, float height,
    int classId, string className, float confidence)
{
    Check(MathF.Abs(box.X - x) < 1e-6f, "X mismatch.");
    Check(MathF.Abs(box.Y - y) < 1e-6f, "Y mismatch.");
    Check(MathF.Abs(box.Width - width) < 1e-6f, "Width mismatch.");
    Check(MathF.Abs(box.Height - height) < 1e-6f, "Height mismatch.");
    Check(box.ClassId == classId && box.ClassName == className, "Classification mismatch.");
    Check(MathF.Abs(box.Confidence - confidence) < 1e-6f, "Confidence mismatch.");
}

static void Check(bool condition, string message)
{
    if (!condition) throw new InvalidOperationException(message);
}

static void ExpectObjectDisposed(Func<object?> action, string message)
{
    try { action(); }
    catch (ObjectDisposedException) { return; }
    throw new InvalidOperationException(message);
}
'@ | Set-Content -LiteralPath (Join-Path $consumer 'Program.cs') -Encoding utf8

$packageReference = "Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime"
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
    <IsPackable>false</IsPackable>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="$packageReference" Version="$Version" />
  </ItemGroup>
</Project>
"@ | Set-Content -LiteralPath (Join-Path $consumer 'Consumer.csproj') -Encoding utf8

$escapedFeed = [Security.SecurityElement]::Escape($feed)
$escapedPlatformSource = [Security.SecurityElement]::Escape($PlatformSource)
@"
<configuration>
  <packageSources>
    <clear />
    <add key="local-closure" value="$escapedFeed" />
    <add key="platform" value="$escapedPlatformSource" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="local-closure">
      <package pattern="Maomi.LLM.*" />
    </packageSource>
    <packageSource key="platform">
      <package pattern="Microsoft.*" />
      <package pattern="System.*" />
      <package pattern="runtime.*" />
      <package pattern="NETStandard.Library" />
    </packageSource>
  </packageSourceMapping>
</configuration>
"@ | Set-Content -LiteralPath (Join-Path $consumer 'NuGet.Config') -Encoding utf8

$project = Join-Path $consumer 'Consumer.csproj'
$projectXml = [xml](Get-Content -Raw -LiteralPath $project)
$directReferences = @($projectXml.Project.ItemGroup.PackageReference)
if ($directReferences.Count -ne 1 -or $directReferences[0].Include -ne $packageReference) {
    throw 'Consumer must contain exactly one ORT backend PackageReference.'
}
$config = Join-Path $consumer 'NuGet.Config'
$jit = Join-Path $root 'jit'
$build = Join-Path $root 'build'
$oldHttpCache = $env:NUGET_HTTP_CACHE_PATH
$env:NUGET_HTTP_CACHE_PATH = $httpCache
try {
    Checked { dotnet restore $project --configfile $config --packages $cache --artifacts-path $build -p:NuGetAudit=false }
    Checked { dotnet build $project -c Release --no-restore -p:NuGetAudit=false -o $jit --artifacts-path $build }
} finally {
    $env:NUGET_HTTP_CACHE_PATH = $oldHttpCache
}

$bindings = foreach ($packageId in $packageIds) {
    $published = Join-Path $feed "$packageId.$Version.nupkg"
    $lowerId = $packageId.ToLowerInvariant()
    $restored = Join-Path $cache "$lowerId/$Version/$lowerId.$Version.nupkg"
    if (-not (Test-Path -LiteralPath $published)) { throw "Published package is missing: $packageId" }
    if (-not (Test-Path -LiteralPath $restored)) { throw "Restored package is missing: $packageId" }
    $publishedHash = Get-FileHash -LiteralPath $published -Algorithm SHA256
    $restoredHash = Get-FileHash -LiteralPath $restored -Algorithm SHA256
    if ($publishedHash.Hash -ne $restoredHash.Hash) { throw "Stale package restored: $packageId" }
    [ordered]@{
        package = $packageId
        version = $Version
        sha256 = $publishedHash.Hash.ToLowerInvariant()
        restoredPath = $restored
    }
}

$dll = Join-Path $jit 'Consumer.dll'
if (-not (Test-Path -LiteralPath $dll)) { throw 'Isolated JIT consumer assembly is missing.' }
$startInfo = [Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = (Get-Command dotnet -CommandType Application).Source
$startInfo.WorkingDirectory = $root
$startInfo.UseShellExecute = $false
$startInfo.ArgumentList.Add($dll)
$startInfo.ArgumentList.Add($fixture)
$startInfo.ArgumentList.Add($marker)
$process = [Diagnostics.Process]::Start($startInfo)
if (!$process) { throw 'Consumer process could not be started.' }
$process.WaitForExit()
if ($process.ExitCode -ne 0) { throw "Consumer process failed: $($process.ExitCode)" }
if (-not $process.HasExited -or (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) {
    throw 'Consumer process did not reach its final resource release boundary.'
}
if (-not (Test-Path -LiteralPath $marker)) { throw 'Consumer did not record completed resource release.' }
$release = Get-Content -Raw -LiteralPath $marker | ConvertFrom-Json
if ($release.package -ne $packageReference -or -not $release.modelClosedWithLiveSession -or
    -not $release.finalSessionDisposed -or $release.releaseBoundary -ne 'process-exit' -or
    $release.processId -ne $process.Id) {
    throw 'Consumer release evidence is incomplete.'
}

$evidence = [ordered]@{
    version = $Version
    targetFramework = 'net11.0'
    directPackageReference = $packageReference
    bindings = @($bindings)
    release = $release
    consumerProcessExitCode = $process.ExitCode
}
$evidence | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $root 'evidence.json') -Encoding utf8
Write-Output "PASS isolated Yolo.OnnxRuntime package consumer: $root"
