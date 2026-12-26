"""Archive the 12-document screen and recompute elapsed stage shares."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
MODELS = ("jevembed-kalm-mini", "jevembed-qwen3-0.6b")
STAGES = ("initial", "Q", "K", "V", "QKPrep", "attention", "merge", "O", "gate", "up", "down")


def collect(root, dest):
    with ZipFile(dest / "screen.zip", "x", compression=ZIP_DEFLATED) as z:
        for name in ("base", "trial", "fold", "inner", "shortblock", "prof", "profnew"):
            z.write(root / f"{name}.json", f"{name}.json")
            for model in MODELS:
                prefix = f"{name}-{model}-doc-w4c8-r0-screen"
                for suffix in (".time", ".csv"):
                    z.write(root / "screen" / (prefix + suffix), prefix + suffix)
                if name.startswith("prof"):
                    z.write(root / f"{name}-{model}.csv", f"{name}-{model}.csv")


def summarize(z):
    for model, layers in zip(MODELS, [24, 28]):
        ordered = None
        for name in ("base", "trial", "fold", "inner", "shortblock", "prof", "profnew"):
            prefix = f"{name}-{model}-doc-w4c8-r0-screen"
            inputs = list(csv.DictReader(io.StringIO(z.read(prefix + ".csv").decode())))
            keys = [(x["key"], int(x["tokens"])) for x in inputs]
            if ordered is None:
                ordered = keys
            if keys != ordered or len(keys) != 12 or any(x["truncated"] != "False" for x in inputs):
                raise ValueError(prefix)
            if not name.startswith("prof"):
                timing, = csv.DictReader(io.StringIO(z.read(prefix + ".time").decode()))
                print(model, name, "ms", timing["ms"], "cpu", timing["cpu"])
                continue
            rows = [list(map(int, x)) for x in csv.reader(io.StringIO(z.read(f"{name}-{model}.csv").decode()))]
            if (any(len(row) != len(STAGES) + 2 or min(row) < 0 for row in rows)
                    or sorted((x[0], x[1]) for x in rows) != sorted((n, i) for _, n in keys for i in range(layers))):
                raise ValueError(f"Unexpected profile {model}/{name}")
            ticks = [sum(x[i + 2] for x in rows) for i in range(len(STAGES))]
            print(model, name, "projection phases %", round(100 * sum(ticks[1:4] + ticks[7:]) / sum(ticks), 2))
            for stage, t in zip(STAGES, ticks):
                yield [model, name, stage, t, round(100 * t / sum(ticks), 3)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.collect:
        args.output.mkdir(exist_ok=True, parents=True)
        collect(args.collect, args.output)
    with ZipFile(args.output / "screen.zip") as z:
        if z.testzip() is not None:
            raise ValueError("Damaged archive")
        data = io.StringIO()
        writer = csv.writer(data, lineterminator="\n")
        writer.writerow(["model", "version", "stage", "ticks", "percent"])
        writer.writerows(summarize(z))
        path = args.output / "stages.csv"
        if args.collect:
            path.write_bytes(data.getvalue().encode())
        elif path.read_bytes() != data.getvalue().encode():
            raise ValueError("Unexpected timing share")
