"""Check paired single-thread projection measurements. Times exclude restoring the gate."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
PROBE = "Maomi.LLM.JevEmbed.Tests.dll"
ORDER = ("base", "new", "new", "base", "base", "new", "new", "base")


def run(paths, folder):
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "probe"
        shutil.copytree(HERE / "probe/bin/Release/net11.0", app)
        with ZipFile(folder / "projections.zip", "x", compression=ZIP_DEFLATED) as z:
            for index, v in enumerate(ORDER):
                shutil.copyfile(paths[v], app / DLL)
                data = subprocess.check_output(["dotnet", app / PROBE], env=env)
                z.writestr(f"{index}-{v}.csv", data)
                print(index, v, flush=True)


def check(folder, write):
    table = io.StringIO()
    shapes = [(rows, w, c, fold) for rows in (12, 256) for w, c, fold in (
        (896, 4864, 0), (896, 4864, 1), (1024, 2048, 0), (1024, 3072, 1))]
    with ZipFile(folder / "projections.zip") as z:
        samples = [list(csv.DictReader(z.read(f"{i}-{v}.csv").decode().splitlines()))
                   for i, v in enumerate(ORDER)]
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["rows", "width", "columns", "fold", "baseMs", "newMs", "timePct"])
    for shape, group in zip(shapes, zip(*samples, strict=True), strict=True):
        if len({x["sha256"] for x in group}) != 1:
            raise ValueError("Projection output changed")
        times = {"base": [], "new": []}
        for v, row in zip(ORDER, group, strict=True):
            ms = float(row["ms_per_call"])
            if (tuple(int(row[k]) for k in ("rows", "width", "columns", "fold")) != shape
                    or row["rounds"] != "5" or int(row["iterations"]) < 1 or not math.isfinite(ms) or ms <= 0):
                raise ValueError("Invalid projection data")
            times[v].append(ms)
        a, b = median(times["base"]), median(times["new"])
        writer.writerow([*shape, round(a, 6), round(b, 6), round(100 * (b / a - 1), 2)])
    out = folder / "projections.csv"
    if write:
        out.write_bytes(table.getvalue().encode())
    if out.read_bytes() != table.getvalue().encode():
        raise ValueError("Projection summary drift")
    print(table.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if bool(args.base) != bool(args.new):
        parser.error("Pass both assembly paths or neither")
    if args.base:
        run(dict(base=args.base, new=args.new), args.output)
    check(args.output, bool(args.base))
