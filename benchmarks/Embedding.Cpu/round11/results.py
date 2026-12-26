"""Archive or verify paired JevEmbed Run measurements using the round 10 traffic and vector checks."""
import argparse
import csv
import io
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("round10_results", HERE.parent / "round10/results.py")
r10 = module_from_spec(spec)
spec.loader.exec_module(r10)

VERSIONS = ("base", "new")
SCENARIOS = {"query": "queries", "doc": "docs"}
RUNS = range(3)


def files():
    return [r10.prefix(version, model, mode, 1, r) + ext
            for version in VERSIONS for model in r10.REFERENCE for mode in SCENARIOS
            for r in RUNS for ext in (".time", ".csv", ".sha256")]


def inspect(read, ref, version, model, mode, r):
    # The version replaces the scenario directory. Keep the round 10 request and timing rules.
    def load(name):
        return read(version + "/" + name.split("/", 1)[1])

    try:
        return r10.inspect(load, ref, SCENARIOS[mode], model, mode, 1, r)
    except ValueError as error:
        raise ValueError(f"{version}/{model}-{mode}-b1-r{r}: {error}") from error


def changes(base, current):
    def pct(key):
        return round(100 * (current[key] / base[key] - 1), 2)

    return dict(timePct=pct("seconds"), throughputPct=pct("vectorsPerSec"), p95Pct=pct("p95ms"),
                cpuPct=pct("cpuSeconds"), allocatedDeltaBytes=current["allocatedBytes"] - base["allocatedBytes"],
                peakDeltaMiB=round(current["peakMiB"] - base["peakMiB"], 4),
                controlledDeltaBytes=current["controlledBytes"] - base["controlledBytes"])


def tables(read):
    ref = r10.reference()
    rounds, summary, paired = [], [], []
    for model in r10.REFERENCE:
        for mode, scenario in SCENARIOS.items():
            count = r10.SERIES[scenario][1][mode]
            totals = {sum(int(x["tokens"]) for x in ref[model, mode, r][:count]) for r in RUNS}
            if len(totals) != 1:
                raise ValueError(f"{model}/{mode}: token count drift")
            info = dict(model=model, mode=mode, batch=1, requests=count, tokens=totals.pop())
            series = {v: [inspect(read, ref, v, model, mode, r) for r in RUNS] for v in VERSIONS}
            medians = {}
            for version, runs in series.items():
                for r, run in enumerate(runs):
                    rounds.append(dict(tag=version, **info, run=r, **run))
                stats = medians[version] = {key: median(x[key] for x in runs) for key in runs[0]}
                summary.append(dict(tag=version, **info, runs=len(runs),
                                    **{k: round(v, 4) for k, v in stats.items()},
                                    **changes(medians["base"], stats),
                                    maxPeakMiB=round(max(x["peakMiB"] for x in runs), 4)))
            for r in RUNS:
                row = dict(**info, run=r)
                for key in series["base"][r]:
                    for version in VERSIONS:
                        row[version + key[0].upper() + key[1:]] = series[version][r][key]
                row.update(changes(series["base"][r], series["new"][r]))
                paired.append(row)
    return {"rounds.csv": rounds, "summary.csv": summary, "paired.csv": paired}


def verify(folder, write):
    with ZipFile(folder / "records.zip") as z:
        if sorted(z.namelist()) != sorted(files()) or z.testzip() is not None:
            raise ValueError("Incomplete or unexpected archive contents")
        data = tables(z.read)
    for name, records in data.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        path, raw = folder / name, buf.getvalue().encode("utf8")
        if write:
            path.write_bytes(raw)
        elif path.read_bytes() != raw:
            raise ValueError(f"Summary drift: {path}")
    print(f"PASS {len(data['rounds.csv'])} runs, {sum(x['requests'] for x in data['rounds.csv'])} vectors")
    for x in data["summary.csv"]:
        print(x["model"], x["mode"], x["tag"], f"{x['seconds']:.4f}s ({x['timePct']:+.2f}%)",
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
