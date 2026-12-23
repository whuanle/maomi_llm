"""Hash the local sources, test inputs and distinct builds used in the report."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def binaries(folder):
    packages = ("Maomi.LLM.Image", "Maomi.LLM.Runtime.Vision", "Maomi.LLM.VisionCpu",
                "Maomi.LLM.Web.", "Maomi.LLM.Runtime.Onnx.", "Maomi.LLM.Runtime.dll",
                "Microsoft.ML.OnnxRuntime.", "SkiaSharp.")
    return {p.name: digest(p) for p in sorted(folder.iterdir())
            if p.is_file() and p.name.startswith(packages) and p.suffix in (".exe", ".dll")}


parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
args = parser.parse_args()
root = Path("artifacts")
snapshot = root / "baseline/files.json"
builds = {"win/base": binaries(args.baseline / "benchmarks/VisionCpu/bin/Release/net11.0")}
for platform in ("win", "linux"):
    for folder in sorted((root / platform).iterdir()):
        if folder.is_dir():
            builds[folder.relative_to(root).as_posix()] = binaries(folder)
for name in ["web-aot3/Maomi.LLM.Web.exe", "cli-aot3/Maomi.LLM.Cli.exe"]:
    builds[name] = digest(root / name)
for feed in ("check-media2/feed", "check-ort2/feed"):
    builds[feed] = {p.name: digest(p) for p in sorted((root / feed).glob("*.nupkg"))}
files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                                 "src/Maomi.LLM.Image*", "src/Maomi.LLM.Runtime.Vision*",
                                 "src/Maomi.LLM.Web", "src/ModelKernels/ParallelProjection.cs",
                                 "tests/Maomi.LLM.Yolo.Tests", "tests/Maomi.LLM.Video.Tests",
                                 "tests/Maomi.LLM.Web.Video.Tests", "tests/Maomi.LLM.Runtime.Tests/Models/Image*",
                                 "benchmarks/VisionCpu", "benchmarks/VisionVideo",
                                 "benchmarks/Maomi.LLM.Yolo.KernelBenchmarks",
                                 "benchmarks/Maomi.LLM.Image.Benchmarks", "Directory.Build.props"])
extensions = {".cs", ".csproj", ".ps1", ".py", ".sh", ".in", ".props", ".targets"}
sources = {name: digest(Path(name)) for name in sorted(files.decode().split("\0"))
           if Path(name).suffix in extensions and Path(name).is_file()}
inputs = [snapshot, root / "coco/manifest.csv", root / "large-jpeg/manifest.csv",
          *sorted((root / "coco").glob("*.txt")), *sorted((root / "yolov8n").glob("*.onnx"))]
result = dict(base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              frozen_files=len(json.loads(snapshot.read_bytes())),
              inputs={p.relative_to(root).as_posix(): digest(p) for p in inputs}, builds=builds, sources=sources)
output = Path(__file__).parent / "results/builds.json"
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(len(sources), "source files,", len(builds), "builds and package sets")
