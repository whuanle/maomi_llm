"""Re-run Qwen3 queries from a completed round11/compare.py run, balancing paired order."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round11"))
import compare

results = compare.results
MODEL = "jevembed-qwen3-0.6b"


def schedule():
    # Primary trial used base first on query runs 0 and 2. Continue alternating.
    for i in range(3, 12):
        for v in results.VERSIONS[::-1 if i % 2 else 1]:
            yield i, v, results.r10.prefix(v, MODEL, "query", 1, i % 3)


def collect(source, dest):
    sys.path.insert(0, str(HERE.parent / "round7"))
    import run7
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    weights = run7.lab.run.root / MODEL / "model.safetensors"
    with TemporaryDirectory() as tmp, ZipFile(dest / "repeat.zip", "x", ZIP_DEFLATED) as z:
        for i, v, stem in schedule():
            app = source / v / "app"
            text = source / f"{MODEL}-query-{i % 3}.tsv"
            prefix = str(Path(tmp) / f"{i}-{v}")
            timing = subprocess.check_output(["dotnet", app / "Driver.dll", MODEL, weights, text,
                                              "4", "1", prefix, "55"], env=env)
            data = Path(prefix + ".bin").read_bytes()
            if data != (source / (stem + ".bin")).read_bytes():
                raise ValueError(stem)
            hashes = [sha256(data[j:j+4096]).hexdigest() for j in range(0, len(data), 4096)]
            z.writestr(f"{i}/{stem}.sha256", "\n".join(hashes) + "\n")
            z.writestr(f"{i}/{stem}.time", timing)
            z.write(prefix + ".csv", f"{i}/{stem}.csv")
            print(i, v, results.r10.rows(timing)[0]["ms"], flush=True)


def verify(dest):
    ref = results.r10.reference()
    with ZipFile(dest / "records.zip") as main, ZipFile(dest / "repeat.zip") as z:
        expected = [f"{i}/{name}.{ext}" for i, v, name in schedule() for ext in ("sha256", "time", "csv")]
        if z.namelist() != expected:
            raise ValueError("Unexpected records")
        def read_run(i, v):
            read = main.read if i < 3 else lambda name: z.read(f"{i}/{name}")
            return results.inspect(read, ref, v, MODEL, "query", i % 3)
        runs = {v: [read_run(i, v) for i in range(12)] for v in results.VERSIONS}
    for label, group in (("primary", range(3)), ("repeat", range(3, 12)), ("all", range(12))):
        for key in ("seconds", "p95ms", "cpuSeconds"):
            a, b = (median(rows[i][key] for i in group) for rows in runs.values())
            pairs = [runs["new"][i][key] / runs["base"][i][key] - 1 for i in group]
            print(f"{label} {key} {a:.4f} -> {b:.4f} {b/a-1:+.2%} paired median {median(pairs):+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source:
        collect(args.source, args.output)
    verify(args.output)
