"""Single-core matrix kernels, three measured calls after warmup for each shape."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round15 import compare as r15  # noqa: E402

SHAPES = [(896, 4864), (4864, 896), (1024, 3072), (3072, 1024), (896, 896), (1024, 2048)]
ROWS = (262, 499, 970)
PAIRS = 6


def schedule():
    for i in range(PAIRS):
        for tag in ("base", "new")[::(-1 if i % 2 else 1)]:
            yield tag, f"{tag}-{i}.csv"


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, ZipFile(args.output / "micro.zip", "x", ZIP_DEFLATED) as archive:
        app = Path(tmp) / "probe"
        shutil.copytree(args.probe, app)
        libs = {}
        for tag, name in schedule():
            dll = app / r15.r14.DLL
            shutil.copyfile(getattr(args, tag), dll)
            digest = sha256(dll.read_bytes()).hexdigest()
            if libs.setdefault(tag, digest) != digest:
                raise ValueError("Library changed")
            data = subprocess.check_output(
                ["dotnet", app / "Maomi.LLM.JevEmbed.Tests.dll", *map(str, ROWS)],
                env=dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0"))
            archive.writestr(name, data)
        archive.writestr("libs.json", json.dumps(libs))


def verify(folder, collect=False):
    timings, outputs = {}, {}
    with ZipFile(folder / "records.zip") as archive:
        builds = {tag: json.loads(archive.read(name + ".json"))["sha256"][r15.r14.DLL]
                  for *_, tag, name in r15.r14.schedule()}
    with ZipFile(folder / "micro.zip") as archive:
        if (archive.testzip() or archive.namelist() != [name for _, name in schedule()] + ["libs.json"]
                or json.loads(archive.read("libs.json")) != builds):
            raise ValueError("Incomplete microbenchmark or mismatched assemblies")
        for tag, name in schedule():
            data = r15.r10.rows(archive.read(name))
            expected = ((n, w, c, i) for n in ROWS for w, c in SHAPES for i in range(1, 4))
            for row, shape in zip(data, expected, strict=True):
                kind = "int8" if max(shape[1:3]) >= 3072 else "fp32"
                digest, ms = row["sha256"], float(row["ms"])
                if (tuple(int(row[k]) for k in ("rows", "width", "columns", "iteration")) != shape
                        or row["type"] != kind or not r15.r14.valid_digest(digest) or not 0 < ms < 10000
                        or outputs.setdefault(shape[:3], digest) != digest):
                    raise ValueError(row)
                timings.setdefault((tag, *shape[:3]), []).append(ms)
    report = []
    for n in ROWS:
        for w, c in SHAPES:
            base, new = (median(timings[tag, n, w, c]) for tag in ("base", "new"))
            report.append(dict(rows=n, width=w, columns=c, baseMs=round(base, 6), newMs=round(new, 6),
                               changePct=round(100 * (new / base - 1), 2)))
    path = folder / "micro.csv"
    if collect:
        path.write_bytes(r15.r14.csv_bytes(report))
    if path.read_bytes().replace(b"\r\n", b"\n") != r15.r14.csv_bytes(report):
        raise ValueError("Microbenchmark table changed")
    print("PASS", len(outputs), "shapes,", sum(map(len, timings.values())), "exact outputs")
    return builds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--probe", type=Path, default=HERE / "probe/bin/Release/net11.0")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.base or args.new:
        if not (args.base and args.new):
            parser.error("Pass both assemblies to measure")
        run(args)
    verify(args.output, bool(args.base))
