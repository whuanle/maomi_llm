"""Collect and verify exploratory measurements without model data or embedding bytes."""
import argparse
import csv
import io
from pathlib import Path
from statistics import median
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import micro

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round11"))
from results import r10

VARIANTS = ("base", "aligned", "r72", "r120", "k192")
ALIGN = ("probe-base-0.csv", "probe-aligned-1.csv", "probe-aligned-2.csv", "probe-base-3.csv")
DOWN = ("base", "r72", "r120", "k192", "base")
LONG = ("base", "k192", "k384", "k384", "k192", "base")


def probes(tag, order):
    return [f"{tag}-{i}-{v}.csv" for i, v in enumerate(order, 1)]


def files():
    for v in VARIANTS:
        for model in r10.REFERENCE:
            for ext in (".csv", ".sha256", ".time"):
                yield v + "/" + r10.prefix("screen", model, "doc", 1, 0) + ext
    yield "aligned.patch"
    for v in ("r72", "r120", "k192", "k384"):
        yield v + "/candidate.patch"
    yield "memory.csv"
    yield from ALIGN
    yield from probes("down", DOWN)
    yield from probes("long", LONG)


def check_samples(z):
    for tag, order, lengths in (("down", DOWN, (128, 256, 512, 1024)), ("long", LONG, (645, 768, 896, 1024))):
        samples = [micro.read(z.read(name)) for name in probes(tag, order)]
        list(micro.check_projections(samples, lengths))
    shapes = ((896, 4864, 0, 8), (896, 4864, 1, 8), (1024, 2048, 0, 24), (1024, 3072, 1, 24))
    for i, (w, c, f, offset) in enumerate(shapes):
        hashes = set()
        for name in ALIGN:
            rows = micro.read(z.read(name))
            if len(rows) != 8:
                raise ValueError(name)
            for side, residue in enumerate((0, offset)):
                row = rows[2 * i + side]
                shape = tuple(int(row[k]) for k in ("width", "columns", "fold", "rows", "offset"))
                if shape != (w, c, f, 256, residue) or not 0 < float(row["ms_per_call"]) < float("inf"):
                    raise ValueError(name)
                hashes.add(row["sha256"])
        if len(hashes) != 1:
            raise ValueError("Alignment changed output")
    sizes = (32768, 524288, 2097152, 8388608, 134217728, 268435456)
    for row, size in zip(micro.read(z.read("memory.csv")), sizes, strict=True):
        samples = [float(row[f"r{i}"]) for i in range(1, 6)]
        if int(row["bytes"]) != size or median(samples) != float(row["median"]) or min(samples) <= 0:
            raise ValueError("Invalid memory probe")


def verify(write=False):
    refs = r10.reference()
    output = io.StringIO()
    with ZipFile(HERE / "screen.zip") as z:
        if z.namelist() != list(files()) or z.testzip():
            raise ValueError("Unexpected screen archive")
        check_samples(z)
        for v in VARIANTS:
            row = dict(variant=v)
            for model, prefix in zip(r10.REFERENCE, ("kalm", "qwen3"), strict=True):
                stats = r10.inspect(lambda name: z.read(v + "/" + name), refs, "screen", model, "doc", 1, 0)
                row[prefix + "Seconds"] = round(stats["seconds"], 5)
                row[prefix + "CpuSeconds"] = round(stats["cpuSeconds"], 5)
            if v == "base":
                writer = csv.DictWriter(output, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    path = HERE / "screen.csv"
    if write:
        path.write_bytes(output.getvalue().encode())
    if path.read_bytes() != output.getvalue().encode():
        raise ValueError("Screen summary drift")
    print(output.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        with ZipFile(HERE / "screen.zip", "x", compression=ZIP_DEFLATED) as archive:
            for name in files():
                archive.write(args.collect / name, name)
    verify(bool(args.collect))
