"""Compare two built encoder consumers, pairing independent processes in both orders."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import time
from collections import defaultdict

from benchmark_encoder import cases, columns


def measure(args):
    import psutil
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
    if args.pairs < 2 or args.pairs % 2:
        raise ValueError("Use a positive even number of pairs")
    with args.path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode", "pair", "version", "cpu_percent", *columns])
        for pair in range(1, args.pairs + 1):
            for mode in (["fast", "packed"] if pair % 4 in (1, 2) else ["packed", "fast"]):
                for version in ("AB" if pair % 2 else "BA"):
                    app = args.old if version == "A" else args.new
                    until = time.monotonic() + 600
                    while time.monotonic() < until:
                        if psutil.cpu_percent(interval=.35) > 25:
                            continue
                        psutil.cpu_percent()
                        p = subprocess.run([app, "--encoder-sweep", args.encoder, args.model, args.reference, mode],
                                           env=env, capture_output=True, text=True, timeout=120)
                        load = psutil.cpu_percent()
                        if p.returncode:
                            raise RuntimeError(p.stderr)
                        print(pair, mode, version, load, flush=True)
                        if load <= 25:
                            break
                    else:
                        raise TimeoutError("System load remained high")
                    data = list(csv.reader(io.StringIO(p.stdout)))
                    if data[0] != columns or len(data) != 49:
                        raise ValueError(p.stdout)
                    for row in data[1:]:
                        writer.writerow([mode, pair, version, load, *row])
                    f.flush()


def summarize(path):
    data = defaultdict(dict)
    outputs = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            case = r["case"]
            key = r["mode"], case, int(r["pair"]), r["version"]
            sample = int(r["sample"])
            ms = float(r["ms"])
            if (sample in data[key] or not 0 <= float(r["cpu_percent"]) <= 25 or not math.isfinite(ms)
                    or ms <= 0 or int(r["allocated"]) != 0 or not 0 <= float(r["maxabs"]) <= .001
                    or not float(r["min_cos"]) > .99999 or case == "retrieval" and int(r["top1"]) != 12):
                raise ValueError(r)
            data[key][sample] = ms
            outputs[case].add((r["workspace"], r["batch"], r["length"], r["sha256"]))
    count = max(k[2] for k in data)
    if count < 2 or count % 2 or set(outputs) != set(cases) or any(len(v) != 1 for v in outputs.values()):
        raise ValueError("Incomplete pairs or different outputs")
    print("mode,case,pairs,median_A_ms,median_B_ms,paired_change_pct,min_pct,max_pct,B_faster")
    for mode in ["fast", "packed"]:
        for case, (_, warm) in cases.items():
            a, b = [], []
            for pair in range(1, count + 1):
                for v, result in [("A", a), ("B", b)]:
                    values = data.pop((mode, case, pair, v))
                    if set(values) != set(range(1, 3 * warm + 1)):
                        raise ValueError("Missing samples")
                    result.append(median(values.values()))
            ratios = [(y/x - 1)*100 for x, y in zip(a, b)]
            print(f"{mode},{case},{count},{median(a):.4f},{median(b):.4f},{median(ratios):.2f},"
                  f"{min(ratios):.2f},{max(ratios):.2f},{sum(x < 0 for x in ratios)}")
    if data:
        raise ValueError("Unexpected samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("encoder", choices=["mini", "bge"])
    for name in ["model", "reference", "old", "new", "path"]:
        run.add_argument(name, type=Path)
    run.add_argument("--pairs", type=int, default=8)
    sub.add_parser("summarize").add_argument("path", type=Path)
    opts = parser.parse_args()
    if opts.command == "run":
        measure(opts)
    summarize(opts.path)
