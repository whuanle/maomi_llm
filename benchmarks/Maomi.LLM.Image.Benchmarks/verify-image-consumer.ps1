param(
    [string] $Root = 'artifacts/image',
    [string] $Version = '0.1.5-vision.20261223',
    [string] $Runtime = 'win-x64',
    [switch] $SkipPack
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$packages = Join-Path $Root 'packages'
$consumer = Join-Path $Root 'consumer'
New-Item -ItemType Directory -Force $consumer | Out-Null
if (!$SkipPack) {
    foreach ($name in 'Maomi.LLM.Image', 'Maomi.LLM.Image.SkiaSharp', 'Maomi.LLM.Image.TurboJpeg') {
        dotnet pack "src/$name" -c Release "-p:MaomiPackageVersion=$Version" -p:NuGetAudit=false -o $packages
        if ($LASTEXITCODE) { throw "Pack failed for $name" }
    }
}
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks>
    <OutputType>Exe</OutputType>
    <IsPackable>false</IsPackable>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Maomi.LLM.Image.TurboJpeg" Version="[$Version]" />
  </ItemGroup>
</Project>
"@ | Set-Content -Encoding UTF8 -LiteralPath "$consumer/Consumer.csproj"
@'
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Image;

byte[] data = File.ReadAllBytes(args[0]);
float[] tensor = new float[3 * 640 * 640];
var result = TurboJpegImageDecoder.DecodeToNchw(data, tensor, 640, 640);
var skia = SkiaImageDecoder.Decode(data, ImagePixelFormat.Rgb24);
var rgba = SkiaImageDecoder.Decode(data, ImagePixelFormat.Rgba32);
var rgb = ImageConverter.Convert(rgba.View, ImagePixelFormat.Rgb24);
if (!rgb.Pixels.Span.SequenceEqual(skia.Pixels.Span))
    throw new InvalidDataException("RGBA conversion mismatch.");
var gray = ImageConverter.Convert(rgb.View, ImagePixelFormat.Gray8);
var nearest = ImageResizer.Resize(rgb.View, 647, 359, ImageResizeMode.Nearest);
for (int y = 0; y < nearest.Height; y++)
for (int x = 0; x < nearest.Width; x++)
{
    int sx = (2 * x + 1) * rgb.Width / (2 * nearest.Width);
    int sy = (2 * y + 1) * rgb.Height / (2 * nearest.Height);
    int index = sy * rgb.Width + sx;
    var src = rgb.Pixels.Span.Slice(3 * index, 3);
    var dst = nearest.Pixels.Span.Slice(3 * (y * nearest.Width + x), 3);
    int expectedGray = (src[0] * 77 + src[1] * 150 + src[2] * 29 + 128) >> 8;
    if (!src.SequenceEqual(dst) || gray.Pixels.Span[index] != expectedGray)
        throw new InvalidDataException("Nearest or grayscale mismatch.");
}
var padded = ImageProcessor.Letterbox(skia.View, 640, 640, 114);
var reference = ImageTensorConverter.ToNchw(padded.Image.View);
if (!result.UsedTurboJpeg || !tensor.AsSpan().SequenceEqual(reference.Values.Span))
    throw new InvalidDataException("Backend or tensor mismatch.");
Console.WriteLine($"{Environment.Version} {RuntimeInformation.RuntimeIdentifier} {Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(tensor.AsSpan())))}");
'@ | Set-Content -Encoding UTF8 -LiteralPath "$consumer/Program.cs"
$fixture = Join-Path $Root 'mixed/0080-1920x1080.jpg'
$project = Join-Path $consumer 'Consumer.csproj'
dotnet restore $project -s $packages -p:NuGetAudit=false
if ($LASTEXITCODE) { throw 'Local package restore failed' }
foreach ($framework in 'net8.0', 'net9.0', 'net10.0', 'net11.0') {
    dotnet run --no-restore --project $project -c Release -f $framework -- $fixture
    if ($LASTEXITCODE) { throw "Consumption failed for $framework" }
}
$hostArguments = @()
if ([System.OperatingSystem]::IsWindows()) { $hostArguments += '-p:OS=Windows_NT' }
dotnet publish $project @hostArguments -c Release -f net11.0 -r $Runtime -p:PublishAot=true -p:NuGetAudit=false --source $packages -o "$Root/aot-$Runtime"
if ($LASTEXITCODE) { throw 'AOT publish failed' }
$entry = if ($Runtime -eq 'win-x64') { 'Consumer.exe' } else { 'Consumer' }
& "$Root/aot-$Runtime/$entry" $fixture
if ($LASTEXITCODE) { throw 'AOT consumption failed' }
