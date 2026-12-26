"""Interleaved, fresh process page measurements. Python 3.12 and psutil."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import psutil


def measure(dll, args, out):
    cmd = ["dotnet", str(dll), args.mode, args.models, args.manifest, str(args.count), str(args.threads)]
    env = dict(os.environ, DOTNET_TieredCompilation="0")
    peak = 0
    with out.open("xb") as stream, subprocess.Popen(cmd, stdout=stream, env=env) as proc:
        parent = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                group = [parent, *parent.children(recursive=True)]
                peak = max(peak, sum(p.memory_info().rss for p in group))
            except psutil.NoSuchProcess:
                pass
            time.sleep(.05)
        if proc.returncode:
            raise RuntimeError(f"failed: {cmd}")
    data = json.loads(out.read_bytes())
    rows = data["samples"]
    assert len(rows) == args.count and len({x["id"] for x in rows}) == args.count
    latency = sorted(x["ms"] for x in rows)
    overhead = [x["ms"] - x["workerMs"] for x in rows if x["workerMs"] is not None]
    summary = dict(rate=data["rate"], p50=statistics.median(latency),
                   p95=latency[math.ceil(.95 * len(rows)) - 1],
                   parentCpuMs=data["cpu"]/len(rows), allocated=data["allocated"]/len(rows),
                   groupMiB=peak / 2**20, parentMiB=data["peak"] / 2**20,
                   outsideWorkerMs=statistics.median(overhead) if overhead else 0)
    return {x["id"]: x["hash"] for x in rows}, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["indra", "indra-det", "tiny", "small", "pleias", "proof", "pleias-proof"])
    for key in ("models", "manifest", "old", "new", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--cores", type=int, nargs="+", required=True)
    p.add_argument("--threads", type=int, choices=[1, 2, 4], default=1)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if args.count <= 0 or args.rounds <= 0:
        p.error("count and rounds must be positive")
    psutil.Process().cpu_affinity(args.cores)
    args.output.mkdir(parents=True, exist_ok=False)
    expected = None
    with (args.output / "metrics.jsonl").open("x") as f:
        for r in range(args.rounds):
            for label in (("old", "new") if r % 2 == 0 else ("new", "old")):
                rows, metrics = measure(getattr(args, label), args, args.output / f"{r}-{label}.json")
                if expected is None:
                    expected = rows
                if rows != expected:
                    raise ValueError(f"output mismatch: {label} round {r}")
                record = json.dumps(dict(round=r, build=label, **metrics))
                print(record, flush=True)
                print(record, file=f, flush=True)


if __name__ == "__main__":
    main()
