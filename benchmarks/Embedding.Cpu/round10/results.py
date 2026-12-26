"""Archive RunBatch timing records or verify the checked-in summaries with the Python standard library."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
# The selected round 9 package uses the previous KaLM and candidate Qwen3 reductions.
REFERENCE = {"jevembed-kalm-mini": ("refSha256", 896), "jevembed-qwen3-0.6b": ("sha256", 1024)}
SERIES = {
    "screen": (1, {"query": 48, "doc": 12}, (1, 2, 4, 8)),
    "queries": (3, {"query": 100}, (1, 2, 4, 8)),
    "docs": (3, {"doc": 32}, (1, 2)),
}


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def reference():
    with ZipFile(HERE.parent / "round9/records.zip") as z:
        ordered = {}
        for x in rows(z.read("compare/quality-vectors.csv")):
            key = x["model"], x["mode"], int(x["round"])
            ordered.setdefault(key, []).append(x)
        return ordered


def prefix(tag, model, mode, batch, r):
    return f"{tag}/{model}-{mode}-b{batch}-r{r}"


def files():
    return [prefix(tag, model, mode, batch, r) + ext
            for tag, (count, cases, sizes) in SERIES.items()
            for model in REFERENCE for mode in cases for batch in sizes for r in range(count)
            for ext in (".time", ".csv", ".sha256")]


def inspect(read, ref, tag, model, mode, batch, r, *, worker_limit=4):
    name = prefix(tag, model, mode, batch, r)
    timing, = rows(read(name + ".time"))
    log = rows(read(name + ".csv"))
    hashes = read(name + ".sha256").decode("ascii").splitlines()
    n = SERIES[tag][1][mode]
    expected = ref[model, mode, r][:n]
    field, dim = REFERENCE[model]
    if len(log) != n or len({x["key"] for x in log}) != n:
        raise ValueError(f"{name}: invalid request count or duplicate key")
    for i, (x, y, digest) in enumerate(zip(log, expected, hashes, strict=True)):
        if (x["key"] != y["key"] or x["tokens"] != y["tokens"] or x["truncated"] != "False"
                or x["dim"] != y["dim"] or int(x["dim"]) != dim or digest != y[field]):
            raise ValueError(f"{name}: request {i} differs from the selected round 9 reference")

    ms = float(timing["ms"])
    if ms <= 0 or any(not math.isfinite(float(v)) or float(v) < 0 for v in timing.values()):
        raise ValueError(f"{name}: invalid process measurements")
    submit, start, end = ([float(x[k]) for x in log] for k in ("submit", "start", "end"))
    if (submit != [0] * 8 + sorted(end)[:-8] or start != sorted(start)
            or not all(a <= b < c <= ms + .001 for a, b, c in zip(submit, start, end))):
        raise ValueError(f"{name}: invalid submission window or timing")
    # A worker owns a whole batch until it publishes all its results under the lock.
    workers = min(worker_limit, 8 // batch)
    running = []
    for i in range(0, n, batch):
        running = [t for t in running if t > start[i]]
        if len(running) >= workers:
            raise ValueError(f"{name}: more than {workers} concurrent batches at row {i}")
        running.append(end[i])
        for j in range(i, min(i + batch, n)):
            if int(log[j]["batch"]) != i // batch or start[j] != start[i] or end[j] != end[i]:
                raise ValueError(f"{name}: inconsistent batch at row {j}")

    tokens = sum(int(x["tokens"]) for x in log)
    latency = sorted(b - a for a, b in zip(submit, end))
    return dict(seconds=ms / 1000, vectorsPerSec=n * 1000 / ms, tokensPerSec=tokens * 1000 / ms,
                p95ms=latency[(n * 95 - 1) // 100], cpuSeconds=float(timing["cpu"]) / 1000,
                allocatedBytes=int(timing["allocated"]), peakMiB=float(timing["peak"]),
                controlledBytes=int(timing["high"]))


def tables(read):
    ref = reference()
    rounds, summary = [], []
    for tag, (count, cases, sizes) in SERIES.items():
        for model in REFERENCE:
            for mode, n in cases.items():
                for batch in sizes:
                    series = [inspect(read, ref, tag, model, mode, batch, r) for r in range(count)]
                    tokens = {sum(int(x["tokens"]) for x in ref[model, mode, r][:n]) for r in range(count)}
                    if len(tokens) != 1:
                        raise ValueError(f"{tag}/{model}/{mode}: token count drift")
                    info = dict(tag=tag, model=model, mode=mode, batch=batch, requests=n, tokens=tokens.pop())
                    for r, x in enumerate(series):
                        rounds.append(dict(**info, run=r, **x))
                    stats = {key: median(x[key] for x in series) for key in series[0]}
                    if batch == 1:
                        base = stats
                    def pct(key):
                        return round(100 * (stats[key] / base[key] - 1), 2)
                    summary.append(dict(**info, runs=count, **{k: round(v, 4) for k, v in stats.items()},
                                        timePct=pct("seconds"), throughputPct=pct("vectorsPerSec"),
                                        p95Pct=pct("p95ms"), maxPeakMiB=round(max(x["peakMiB"] for x in series), 4)))
    return {"rounds.csv": rounds, "summary.csv": summary}


def verify(folder, write):
    with ZipFile(folder / "records.zip") as z:
        if sorted(z.namelist()) != sorted(files()) or z.testzip() is not None:
            raise ValueError("Incomplete or unexpected archive contents")
        data = tables(z.read)
    for name, records in data.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
        path, raw = folder / name, buf.getvalue().encode("utf8")
        if write:
            path.write_bytes(raw)
        elif path.read_bytes() != raw:
            raise ValueError(f"Summary drift: {path}")
    print(f"PASS {len(data['rounds.csv'])} runs, {sum(x['requests'] for x in data['rounds.csv'])} vectors")
    for x in data["summary.csv"]:
        if x["tag"] != "screen":
            print(x["model"], x["mode"], f"b{x['batch']}", f"{x['seconds']:.4f}s",
                  f"{x['vectorsPerSec']:.2f} vectors/s", f"P95 {x['p95ms']:.3f} ms ({x['p95Pct']:+.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.output:
            parser.error("--collect requires a new --output directory")
        args.output.mkdir(parents=True, exist_ok=False)
        with ZipFile(args.output / "records.zip", "x", compression=ZIP_DEFLATED) as z:
            for name in files():
                z.write(args.collect / name, name)
    verify(args.output or HERE, write=args.collect is not None)
