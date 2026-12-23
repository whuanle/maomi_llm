"""Build an isolated CPU reference host from the benchmark's and production wrappers' sources."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[3]
ref = root / "benchmarks/OcrCpu/reference"
runner = ref.parent / "Runner"
src = root / "src"
work = root / "artifacts/ocr-cpu/reference"
target = work / "host-src"
dest = work / "host"
base = work.parent / "base"
target.mkdir(parents=True, exist_ok=True)
dest.mkdir(parents=True, exist_ok=True)
digests = {}


def read(path):
    digests[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path.read_text(encoding="utf-8-sig")


def write(name, s):
    (target / name).write_text(s, encoding="utf-8")


def part(text, begin, end):
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"Unexpected source boundaries {begin!r}..{end!r}")
    i = text.index(begin)
    return text[i:text.index(end, i)]


# Extract production preprocessing, DB and reading order. Keep the same 640x640
# geometry and tiny-model foreground thresholds. Only replace the network call.
det = read(src / "Maomi.LLM.Runtime.Ocr.PpOcrV6/PpOcrV6Detector.cs")
detect = part(det, "    public IReadOnlyList<PpOcrV6Box> Detect(", "    /// <summary>Detect and read")
detect = detect.replace("RunMap(cancellationToken, allowWorkers);","_session.Run(_input, _map, cancellationToken);")
extract = part(det, "    private List<PpOcrV6Box> Extract(", "    public void Dispose()")
write("Detector.cs", """
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
""" + part(det, "public readonly record struct PpOcrV6Box", "/// <summary>Reusable CPU") + """
internal sealed class Detector(Request request)
{
    private const int _side = 640;
    private const float _threshold = .4f;
    private readonly float[] _input = request.Input, _map = request.Output;
    private readonly byte[] _pixels = new byte[3 * _side * _side];
    private readonly int[] _queue = new int[_side * _side];
    private readonly object _gate = new();
    private readonly bool _disposed = false;
    private readonly Request _session = request;
""" + detect + extract + "}\n")

for name in ["CtcDecoder.cs", "ImagePreprocessor.cs"]:
    write(name, read(src / "Maomi.LLM.Runtime.Ocr.PaddleCtc" / name))
write("LineFit.cs", read(runner / "LineFit.cs"))
for name in ["Engines.cs", "OpenVino.cs"]:
    write(name, read(ref / name))

# Generate one copy of the timing loop. The original Runner remains untouched.
s = read(runner / "Program.cs")
wrapper = """
using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
if (args.Length != 9) throw new ArgumentException("mode manifest split out rec det workers threads engine");
var (mode, manifest, split, output) = (args[0], args[1], args[2], args[3]);
if (mode is not ("page" or "pixels" or "crop" or "line")) throw new ArgumentException(mode);
var workers = int.Parse(args[6]);
var threads = int.Parse(args[7]);
if (workers < 1 || threads < 1 ||
    checked(workers * threads) > System.Numerics.BitOperations.PopCount((ulong)Process.GetCurrentProcess().ProcessorAffinity))
    throw new ArgumentException("CPU budget exceeded");
bool pages = mode is "page" or "pixels";
bool rec = mode != "pixels";
""" + part(s, "var root = Path.GetDirectoryName", "var module = args[8]") + """
var timer = Stopwatch.StartNew();
using var networks = new Networks(args[8], workers, threads);
var detectors = pages ? networks.Load(args[5], [1,3,640,640], [1,1,640,640])
    .Select(r => new Detector(r)).ToArray() : [];
var dictionaryPath = Path.Combine(Path.GetDirectoryName(args[4])!, "ctc-characters.json");
var chars = rec ? JsonSerializer.Deserialize<string[]>(File.ReadAllBytes(dictionaryPath))! : [];
var readers = rec ? networks.Load(args[4], [1,3,48,320], [1,40,6625])
    .Select(r => new Reader(r, chars)).ToArray() : [];
var loadMs = timer.Elapsed.TotalMilliseconds;
var results = new Result[cases.Length];
""" + part(s, "var first = Run(warm[0]", "long controlled = ") + part(
    s, "var cpu = process.TotalProcessorTime;", "foreach (var session in sessions)") + """
networks.Dispose();
""" + part(s, "var success = results.Count", "if (export) File.WriteAllLines") + """
if (success != cases.Length) Environment.ExitCode = 2;

""" + part(s, "Result Run(Sample", "        if (network)\n") + part(
    s, "        var image = item.Image;", "            if (export)\n") + """
            {
""" + part(s, "                long t = Stopwatch.GetTimestamp();", "            if (export && index >= 0)") + part(
    s, "            row.Boxes = new Box[boxes.Count];", "    void Save(float[] values,") + "}\n" + s[s.index("static double Elapsed("):]
wrapper = wrapper.replace("export || ", "").replace(
    "    if (network) item.Tensor = MemoryMarshal.Cast<byte, float>(raw).ToArray();", "").replace(
    "workers, fp32, version=args[8]", "workers, threads, fp32=true, version=args[8]").replace(
    "allocation, controlled, remaining, gc", "allocation, gc")
write("Program.cs", wrapper)
write("Host.csproj", """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net11.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <IsAotCompatible>false</IsAotCompatible>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <NoWarn>$(NoWarn);CA1416</NoWarn>
  </PropertyGroup>
  <ItemGroup>
    <Reference Include="../../base/Maomi.LLM.Image*.dll" />
    <Reference Include="../../base/Maomi.LLM.Runtime.dll" />
    <Reference Include="../../base/Maomi.LLM.Runtime.Ocr.dll" />
    <Reference Include="../../base/Maomi.LLM.Runtime.Ocr.Helper.dll" />
    <Reference Include="../../base/SkiaSharp.dll" />
    <PackageReference Include="Microsoft.ML.OnnxRuntime.Managed" Version="1.32.0" />
  </ItemGroup>
</Project>
""")
subprocess.run(["dotnet", "build", str(target / "Host.csproj"), "-c", "Release", "-o", str(dest),
                "-p:RestorePackagesPath=" + str(work / "nuget"), "-m:1"], check=True)
packages = work / "venv/Lib/site-packages"
for lib in [base / "runtimes/win-x64/native/libSkiaSharp.dll",
            packages / "onnxruntime/capi/onnxruntime.dll"]:
    shutil.copy2(lib, dest)
    digests[lib.name] = hashlib.sha256(lib.read_bytes()).hexdigest()
for lib in (packages / "openvino/libs").glob("*.dll"):
    shutil.copy2(lib, dest)
    digests[lib.name] = hashlib.sha256(lib.read_bytes()).hexdigest()
(dest / "sources.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")
