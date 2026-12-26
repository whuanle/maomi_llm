"""Reverse the paired short-query order for Qwen3 only. Keep the primary results intact."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
MODEL = "jevembed-qwen3-0.6b"


def collect(dest):
    from run9 import old, OUT
    run = old.run
    run.lab, run.out = OUT, OUT / "repeat"
    run.out.mkdir(exist_ok=False)
    old.psutil.Process().cpu_affinity([0, 2, 4, 6])
    for r in range(3):
        for version in (("full", "base") if r % 2 == 0 else ("base", "full")):
            run.execute(MODEL, "query", version, 4, 8, r, mask="55", flags=["packed"], tag="-repeat")
            stem = f"{version}-{MODEL}-query-w4c8-r{r}"
            raw = (OUT / (stem + "-repeat.bin")).read_bytes()
            if raw != (OUT / (stem + "-compare.bin")).read_bytes():
                raise ValueError(f"Vector drift at {stem}")
            (run.out / (stem + ".sha256")).write_text(sha256(raw).hexdigest(), encoding="ascii")
    with ZipFile(dest / "repeat.zip", "x", compression=ZIP_DEFLATED) as z:
        for path in sorted(run.out.iterdir()):
            z.write(path, path.name)


def verify(dest):
    def read(z, name):
        return list(csv.DictReader(z.read(name).decode().splitlines()))

    with ZipFile(dest / "records.zip") as primary, ZipFile(dest / "repeat.zip") as repeat:
        quality = read(primary, "compare/quality-rounds.csv")
        for version in ("base", "full"):
            series = []
            for r in range(3):
                stem = f"{version}-{MODEL}-query-w4c8-r{r}"
                rows = read(repeat, stem + "-repeat.csv")
                orig = read(primary, "compare/" + stem + "-compare.csv")
                for a, b in zip(rows, orig, strict=True):
                    if any(a[k] != b[k] for k in ("key", "tokens", "truncated", "dim")):
                        raise ValueError(stem)
                q, = [x for x in quality if x["model"] == MODEL and x["mode"] == "query" and x["round"] == str(r)]
                if repeat.read(stem + ".sha256").decode() != q["sha256" if version == "full" else "refSha256"]:
                    raise ValueError(f"Hash drift at {stem}")
                end = [float(x["end"]) for x in rows]
                submit = [float(x["submit"]) for x in rows]
                if len(rows) != 100 or submit != [0] * 8 + sorted(end)[:-8]:
                    raise ValueError(stem)
                series.append(sorted(b - a for a, b in zip(submit, end))[94])
            print(version, "P95 ms", [round(x, 3) for x in series], "median", round(median(series), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.collect:
        collect(args.output)
    verify(args.output)
