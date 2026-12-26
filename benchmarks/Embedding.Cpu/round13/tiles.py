"""Compare all four wide-projection shapes, checking every six-row remainder against the baseline."""
import argparse
import csv
from hashlib import sha256
import io
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
ORDER = ("base", "new", "new", "base", "new", "base", "base", "new")
SHAPES = ((4864, 896, 8), (3072, 1024, 24), (1024, 3072, 24), (2048, 1024, 24))
LENGTHS = (128, 129, 130, 131, 132, 133, 262, 386, 499)


def run(paths, dest):
    dest.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0")
    with TemporaryDirectory() as tmp, ZipFile(dest / "tiles.zip", "x", ZIP_DEFLATED) as z:
        app = Path(tmp) / "app"
        shutil.copytree(HERE.parent / "round12/probe/bin/Release/net11.0", app)
        for v, path in paths.items():
            z.writestr(v + ".dll.sha256", sha256(path.read_bytes()).hexdigest())
        for i, version in enumerate(ORDER):
            shutil.copyfile(paths[version], app / DLL)
            sample = subprocess.check_output(["dotnet", app / "Maomi.LLM.JevEmbed.Tests.dll", "--medium"], env=env)
            z.writestr(f"{i}-{version}.csv", sample)
            print(i, version, flush=True)


def check(samples, shapes, rounds):
    for shape, group in zip(shapes, zip(*samples, strict=True), strict=True):
        hashes = {x["sha256"] for x in group}
        if len(hashes) != 1 or len(bytes.fromhex(hashes.pop())) != 32:
            raise ValueError(f"Output mismatch {shape}")
        for row in group:
            actual = tuple(int(row[k]) for k in ("rows", "width", "columns", "offset", "fold"))
            ms = float(row["ms_per_call"])
            if (actual != shape or int(row["rounds"]) != rounds or int(row["iterations"]) < 1
                    or not math.isfinite(ms) or ms <= 0):
                raise ValueError(f"Bad record {row}")
        yield shape, [float(x["ms_per_call"]) for x in group]


def read(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))


def verify(dest, write=False):
    with ZipFile(dest / "tiles.zip") as z:
        names = [f"{i}-{tag}.csv" for i, tag in enumerate(ORDER)]
        if z.namelist() != ["base.dll.sha256", "new.dll.sha256", *names] or z.testzip():
            raise ValueError("Unexpected projection archive")
        samples = [read(z, name) for name in names]
    shapes = [(n, w, c, offset, 0) for n in LENGTHS for w, c, offset in SHAPES]
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["rows", "remainder", "width", "columns", "baseMs", "newMs", "timePct"])
    grouped = {True: [], False: []}
    for (n, w, c, _, _), times in check(samples, shapes, 5):
        a, b = (median(t for t, v in zip(times, ORDER, strict=True) if v == tag) for tag in ("base", "new"))
        pct = (b / a - 1) * 100
        grouped[n % 6 >= 2].append(pct)
        writer.writerow([n, n % 6, w, c, round(a, 6), round(b, 6), round(pct, 2)])
    path = dest / "tiles.csv"
    if write:
        path.write_bytes(table.getvalue().encode())
    if path.read_bytes() != table.getvalue().encode():
        raise ValueError("Projection summary mismatch")
    for changed, values in grouped.items():
        print(f"New tail={changed}, faster {sum(x < 0 for x in values)}/{len(values)}, median {median(values):+.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if bool(args.base) != bool(args.new):
        parser.error("Use both assemblies or neither")
    if args.base:
        run(dict(base=args.base, new=args.new), args.output)
    verify(args.output, bool(args.base))
