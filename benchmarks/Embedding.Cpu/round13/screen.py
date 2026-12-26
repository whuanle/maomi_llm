"""Summarize the single-core exploratory runs. Never install the experimental kernels."""
import argparse
import csv
import io
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

from tiles import HERE, SHAPES, check, read

ORDER = {
    "dot": ("base", "flat", "w", "x", "xw", "base"),
    "down": ("base", "k", "t", "kt", "p", "kp", "kb", "base"),
}
DOT = ((896, 4864, 8, 0), (896, 4864, 8, 1), (1024, 2048, 24, 0), (1024, 3072, 24, 1))


def files():
    return [f"{tag}-{i}-{v}.csv" for tag, versions in ORDER.items() for i, v in enumerate(versions)]


def verify(write=False):
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["group", "variant", "shapes", "faster", "medianTimePct"])
    with ZipFile(HERE / "screen.zip") as z:
        if z.namelist() != files() or z.testzip():
            raise ValueError("Screen archive mismatch")
        for tag, order in ORDER.items():
            dims = DOT if tag == "dot" else [(*shape, 0) for shape in SHAPES]
            shapes = [(n, *shape) for n in (129, 262, 393, 499) for shape in dims]
            samples = [read(z, f"{tag}-{i}-{v}.csv") for i, v in enumerate(order)]
            runs = list(check(samples, shapes, 3))
            for i, v in enumerate(order[1:-1], 1):
                changes = [(2 * ms[i] / (ms[0] + ms[-1]) - 1) * 100 for _, ms in runs]
                writer.writerow([tag, v, len(changes), sum(x < 0 for x in changes), round(median(changes), 2)])
    path = HERE / "screen.csv"
    if write:
        path.write_bytes(table.getvalue().encode())
    if path.read_bytes() != table.getvalue().encode():
        raise ValueError("Screen summary drift")
    print(table.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        with ZipFile(HERE / "screen.zip", "x", ZIP_DEFLATED) as archive:
            for name in files():
                archive.write(args.collect / name, name)
    verify(bool(args.collect))
