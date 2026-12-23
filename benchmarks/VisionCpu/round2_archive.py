"""Package round-two sources and raw measurements, excluding datasets and service state."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path("artifacts/round2")
TABLES = Path(__file__).with_name("round2-results")
EXCLUDE = {"bin", "obj", "data", "packages", "fresh-nuget", "feed", "feed-build",
           "runtimes", "wwwroot", "__pycache__", ".git", "publish", "staged"}
SOURCE = {".cs", ".csproj", ".in", ".props", ".targets", ".ps1", ".py", ".sh"}
RESULTS = {".csv", ".json", ".jsonl", ".tsv", ".warm", ".output", ".asm", ".log",
           ".sha256", ".txt", ".ndjson"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(folder, extensions):
    for current, dirs, names in folder.walk():
        dirs[:] = [d for d in dirs if d not in EXCLUDE and not (current / d).is_junction()]
        for name in names:
            file = current / name
            if file.suffix in extensions and not name.endswith((".deps.json", ".runtimeconfig.json")):
                yield file


def source_manifest():
    frozen = ROOT / "frozen"
    baseline = json.loads((frozen / "builds.json").read_bytes())
    for name, digest in baseline["sources"].items():
        if sha(frozen / name) != digest:
            raise ValueError(name)
    for name, digest in baseline["inputs"].items():
        if sha(Path("artifacts") / name) != digest:
            raise ValueError(name)
    names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
        "src/Maomi.LLM.Image*", "src/Maomi.LLM.Runtime.Vision*", "src/Maomi.LLM.Web",
        "src/ModelKernels/ParallelProjection.cs", "tests/Maomi.LLM.Yolo.Tests",
        "tests/Maomi.LLM.Video.Tests", "tests/Maomi.LLM.Web.Video.Tests",
        "tests/Maomi.LLM.Runtime.Tests/Models/Image*", "tests/Maomi.LLM.Runtime.Tests/SuiteRegistry.cs",
        "tests/Maomi.LLM.Runtime.Tests/Maomi.LLM.Runtime.Tests.csproj", "tools/video",
        "benchmarks/VisionCpu", "benchmarks/VisionVideo", "benchmarks/Maomi.LLM.Yolo.KernelBenchmarks",
        "benchmarks/Maomi.LLM.Image.Benchmarks", "Directory.Build.props", "Directory.Build.targets"])
    sources = {Path(name) for name in names.decode().split("\0")
               if Path(name).suffix in SOURCE and Path(name).is_file()}
    sources.add(Path("tools/video/ffmpeg-vendor-linux-x64.exports.txt"))
    builds = {}
    for name in ["r2final", "web-final", "web-native", "vfinal", "qos", "grouped", "ten", "v512"]:
        builds[name] = {file.name: sha(file) for file in sorted((ROOT / name).glob("Maomi.LLM.*"))
                        if file.suffix in (".dll", ".exe")}
    manifest = dict(base_commit=baseline["base_commit"], frozen_source_count=len(baseline["sources"]),
                    inputs=baseline["inputs"], builds=builds,
                    sources={p.as_posix(): sha(p) for p in sorted(sources)})
    (TABLES / "builds.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return sources


def archive(docs, output):
    sources = source_manifest()
    records = set(sources)
    for directory in ROOT.iterdir():
        if directory.name == "aot":
            records.update([directory / "evidence.zip", directory / "evidence.sha256", directory / "verified.log"])
        elif directory.name == "video":
            records.update(file for file in directory.iterdir() if file.suffix in {".log", ".py", ".csv", ".json"})
            for name in ["ab01", "ab02", "pass1"]:
                records.update(files(directory / name, RESULTS))
            records.add(directory / "src-final/artifacts/p2/evidence.json")
        elif directory.is_dir():
            records.update(files(directory, RESULTS | SOURCE))
        elif directory.suffix in RESULTS | SOURCE:
            records.add(directory)
    for name in ["VisionCpu", "VisionVideo", "Maomi.LLM.Yolo.KernelBenchmarks", "Maomi.LLM.Image.Benchmarks"]:
        records.update(files(Path("benchmarks") / name, RESULTS | SOURCE | {".svg", ".md"}))
    for name in ["coco", "large-jpeg"]:
        records.add(Path("artifacts") / name / "manifest.csv")
        records.update((Path("artifacts") / name).glob("*.txt"))
    records.update(Path("artifacts/video").glob("*.json"))
    records.update([Path("artifacts/vision-cpu-evidence-20261223.sha256"), Path("docs/model-cpu-optimization.md"),
                    Path("docs/superpowers/plans/2026-12-23-vision-cpu-round2.md"),
                    Path("src/Maomi.LLM.Runtime.Vision.Yolo/README.md"), Path("src/Maomi.LLM.Web/README.md")])
    entries = {p.as_posix(): p for p in sorted(records)}
    for language in ["zh", "en"]:
        section = docs / language / "maomi_runtime"
        pages = [section / (name + ".md") for name in ["01-download", "08-image", "09-vision", "11-video",
                                                         "appendix/01-model-performance", "appendix/04-benchmarks"]]
        for path in [*pages, *section.glob("images/vision-r2-*.svg"), *section.glob("data/vision-r2-*.csv")]:
            entries["maomi-docs/" + path.relative_to(docs).as_posix()] = path
    pending = output.with_suffix(".tmp")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as bundle:
        for name, path in entries.items():
            bundle.write(path, name)
    with zipfile.ZipFile(pending) as bundle:
        bad = bundle.testzip()
        if bad or len(bundle.filelist) != len(entries):
            raise ValueError(bad or "file count")
    digest = sha(pending)
    pending.replace(output)
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n")
    print(len(sources), "sources", len(entries), "records", output.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docs", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vision-cpu-round2-20261223.zip"))
    args = parser.parse_args()
    archive(args.docs, args.output)
