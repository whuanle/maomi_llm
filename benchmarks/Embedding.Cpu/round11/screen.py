"""Collect the 12-document screen. No vectors, weights or raw texts are archived."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from results import HERE, r10

VARIANTS = ("base", "inner", "rows", "innerrows", "block", "tail", "unroll", "ptr", "const", "inline",
            "panel", "panelinline", "ptrinline", "panellong", "panellongfixed")


def collect(path):
    with ZipFile(HERE / "screen.zip", "x", compression=ZIP_DEFLATED) as archive:
        for v in VARIANTS:
            for model in r10.REFERENCE:
                for ext in (".csv", ".sha256", ".time"):
                    entry = v + "/" + r10.prefix("screen", model, "doc", 1, 0) + ext
                    archive.write(path / entry, entry)


def verify(write):
    refs = r10.reference()
    output = io.StringIO()
    with ZipFile(HERE / "screen.zip") as z:
        if len(z.namelist()) != len(VARIANTS) * len(r10.REFERENCE) * 3 or z.testzip():
            raise ValueError("Unexpected archive")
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
    print(f"PASS {len(VARIANTS)} configurations, {len(VARIANTS) * 24} vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    verify(bool(args.collect))
