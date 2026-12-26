"""Run the final down-projection A/B or independently verify the recorded five-round samples."""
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
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
ORDER = ("base", "new", "new", "base", "new", "base", "base", "new")


def read(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def check_projections(samples, lengths):
    shapes = [(n, w, c, offset) for n in lengths for w, c, offset in ((4864, 896, 8), (3072, 1024, 24))]
    for shape, group in zip(shapes, zip(*samples, strict=True), strict=True):
        if len({x["sha256"] for x in group}) != 1 or len(group[0]["sha256"]) != 64:
            raise ValueError(f"Output mismatch at {shape}")
        for row in group:
            dims = tuple(int(row[k]) for k in ("rows", "width", "columns", "offset"))
            ms = float(row["ms_per_call"])
            if (dims != shape or int(row["iterations"]) < 1 or row["fold"] != "0" or row["rounds"] != "5"
                    or ms <= 0 or not math.isfinite(ms)):
                raise ValueError(f"Invalid measurement for {shape}")
        yield shape, group


def run(paths, dest):
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0")
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "app"
        shutil.copytree(HERE / "probe/bin/Release/net11.0", probe)
        with ZipFile(dest / "micro.zip", "x", compression=ZIP_DEFLATED) as z:
            for i, version in enumerate(ORDER):
                shutil.copyfile(paths[version], probe / DLL)
                data = subprocess.check_output(["dotnet", probe / "Maomi.LLM.JevEmbed.Tests.dll", "--long"], env=env)
                z.writestr(f"{i}-{version}.csv", data)
                print(i, version, flush=True)


def verify(dest, write=False):
    with ZipFile(dest / "micro.zip") as z:
        samples = [read(z.read(f"{i}-{v}.csv")) for i, v in enumerate(ORDER)]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["rows", "width", "columns", "offset", "baseMs", "newMs", "timePct"])
    for shape, group in check_projections(samples, [645, 768, 896, 1024]):
        a, b = (median(float(x["ms_per_call"]) for x, tag in zip(group, ORDER, strict=True) if tag == v)
                for v in ("base", "new"))
        writer.writerow([*shape, round(a, 6), round(b, 6), round((b / a - 1) * 100, 2)])
    if write:
        (dest / "micro.csv").write_bytes(buf.getvalue().encode())
    if (dest / "micro.csv").read_bytes() != buf.getvalue().encode():
        raise ValueError("Projection summary mismatch")
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if bool(args.base) != bool(args.new):
        parser.error("Pass both assembly paths or neither.")
    if args.base:
        run(dict(base=args.base, new=args.new), args.output)
    verify(args.output, bool(args.base))
