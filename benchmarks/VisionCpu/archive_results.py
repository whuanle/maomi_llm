"""Bundle measurement records without model weights, test media or server data directories."""
from pathlib import Path
import hashlib
import zipfile

root = Path("artifacts")
folders = {"baseline", "accept-full", "final-full", "managed-full", "ort-full", "win-full",
           "win-check", "jpeg-final", "reference", "reference-final", "gst", "yuv-detection",
           "kernel", "video"}
prefixes = ("amd-", "win-", "windows-", "http-", "diff-")
skip = {"bin", "obj", "packages", "feed", "feed-build", "data", "clips", "runtimes", "wwwroot"}
suffixes = {".csv", ".json", ".jsonl", ".asm", ".tsv", ".ndjson", ".output"}
records = set()
for folder in root.iterdir():
    if not folder.is_dir() or not (folder.name in folders or folder.name.startswith(prefixes)):
        continue
    for path in folder.rglob("*"):
        if skip.intersection(path.parts) or path.name.endswith((".deps.json", ".runtimeconfig.json")):
            continue
        if path.suffix in suffixes and path.is_file():
            records.add(path)
for name in ("check-ort2", "check-media2"):
    records.add(root / name / "evidence.json")
for name in ("coco", "large-jpeg"):
    records.add(root / name / "manifest.csv")
    records.update((root / name).glob("*.txt"))
records.add(root / "image/image-cpu-2026-12-23.zip")
for pattern in ["*.log", "linux-*.sh", "kernel/**/*.log", "kernel/**/*.f32le.bin",
                "examples/*/Demo.csproj", "examples/*/Program.cs", "video/linux-logs/*.log",
                "video/*.log", "video/*.py", "image/final.csv", "image/base-verification.csv", "video/*/*/run.log", "video/*/*/replay.log"]:
    records.update(root.glob(pattern))
records.add(Path("docs/model-cpu-optimization.md"))
for folder in ["VisionCpu", "VisionVideo", "Maomi.LLM.Yolo.KernelBenchmarks",
               "Maomi.LLM.Image.Benchmarks"]:
    records.update(path for path in (Path("benchmarks") / folder).rglob("*")
                   if path.is_file() and not skip.intersection(path.parts)
                   and path.suffix in suffixes | {".md", ".py", ".ps1", ".cs", ".csproj", ".in", ".sh", ".svg"})
output = root / "vision-cpu-evidence-20261223.zip"
with zipfile.ZipFile(output.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
    for path in sorted(records):
        archive.write(path, path.as_posix())
with zipfile.ZipFile(output.with_suffix(".tmp")) as archive:
    if (bad := archive.testzip()) is not None:
        raise ValueError(bad)
output.with_suffix(".tmp").replace(output)
with output.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n")
print(len(records), output.stat().st_size, digest)
