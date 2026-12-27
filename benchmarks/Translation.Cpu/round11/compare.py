"""Replay the round-10 FilteredAdapter binaries alongside this tree and CT2."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round10"))
from replay import FAMILIES, build, run

ENGINES = ("previous", "filtered", "ct2")


def measure(args, family, turn, *, reverse=False, destination=None):
    lock = args.lab / "formal.lock"
    folder = (destination or args.out) / f"{family}-{turn}"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.25)
    try:
        order = ENGINES[turn:] + ENGINES[:turn]
        for engine in reversed(order) if reverse else order:
            binary = args.old if engine == "previous" else args.out
            run(args.lab, folder / engine, binary, family, turn, "ct2" if engine == "ct2" else "filtered")
            print(family, turn, engine, flush=True)
    finally:
        lock.rmdir()
    time.sleep(1)


def verify(args, family, turn, *, extended=False):
    folder = args.out / f"{family}-{turn}"
    original = args.old / f"{family}-{turn}/filtered/results.json"
    previous = json.loads(original.read_bytes())
    ids = [json.loads(line)["id"] for line in (args.lab / f"dev-en-zh-{turn}.jsonl").read_bytes().splitlines()]
    if len(ids) != 100 or len(set(ids)) != 100 or [r["id"] for r in previous["results"]] != ids:
        raise ValueError("Invalid FLORES input")
    fields = ("text", "ids", "sourceTokens", "inputTokens", "generated", "limit")
    reference = [[r["output"][key] for key in fields] for r in previous["results"]]
    for engine in ENGINES:
        report, = [p for p in (folder / engine).rglob("*.json") if p.name != "command.json"]
        obj = json.loads(report.read_bytes())
        s = obj["summary"]
        rows = obj["results"]
        if (s["family"], s["affinity"], s["cores"], s["clients"], s["success"]) != (family, 85, 4, 8, 100):
            raise ValueError(s)
        if engine == "ct2":
            if (s["ct2"], s["computeType"], s["batchSize"], s["intra"], s["workers"]) != ("4.9.3", "float32", 8, 4, 1):
                raise ValueError(s)
        else:
            if s["adapter"] != "FilteredAdapter" or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
                raise ValueError(s)
            old = previous["summary"]
            if engine == "previous" and (s["assembly"], s["runner"]) != (old["assembly"], old["runner"]):
                raise ValueError("The baseline binary changed")
            if (s["layout"], s["workers"], s["beam"], s["path"]) != (
                    old["layout"], old["workers"], old["beam"], old["path"]):
                raise ValueError("Changed admission settings")
        if [r["id"] for r in rows] != ids or any(r["status"] != "ok" for r in rows):
            raise ValueError(report)
        outputs = [[r["output"][key] for key in fields] for r in rows]
        if outputs != reference:
            raise ValueError(f"{report} changed translation or generated IDs")
        long_rows = [r["ms"] for r in rows if r["output"]["generated"] > 40]
        result = dict(family=family, turn=turn, engine=engine, rate=s["rate"], p50=s["p50"], p95=s["p95"],
                      cpu_ms=s["cpuMs"] / 100, peak_mib=s["peak"] / 2**20, load_ms=s["loadMs"],
                      first_ms=s["firstMs"], success=s["success"], assembly=s["assembly"],
                      long_count=len(long_rows), long_total_ms=sum(long_rows), budget_peak=s.get("budgetPeak"),
                      outputs=sha256(json.dumps(outputs).encode()).hexdigest())
        if extended:
            durations = sorted(row["ms"] for row in rows)
            if durations[94] != s["p95"]:
                raise ValueError(f"{report} has inconsistent P95")
            result.update(p99=durations[98], allocated_bytes=s.get("allocatedBytes"),
                          busy_cores=s["cpuMs"] / (1000 * s["seconds"]), runner=s.get("runner"))
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    parser.add_argument("--old", type=Path, default=Path("G:/mt10/v2"))
    parser.add_argument("--mode", choices=("all", "build", "run", "verify"), default="all")
    parser.add_argument("--extended", action="store_true", help="Include round-12 latency, allocation, CPU and runner fields")
    parser.add_argument("--turns", type=int, nargs="+", choices=range(3), default=range(3))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if len(set(args.turns)) != len(args.turns) or len(set(args.families)) != len(args.families):
        parser.error("Select each model and turn once")
    if args.mode in ("all", "run") and any(
            (args.out / f"{model}-{turn}").exists() for model in args.families for turn in args.turns):
        parser.error("Use --mode verify for existing reports or run in a fresh directory")
    if args.mode in ("all", "build"):
        if args.out.exists():
            parser.error("Build in a new output directory")
        psutil.Process().cpu_affinity([12, 13, 14, 15])
        build(args.out)
    if args.mode != "build":
        if args.mode != "verify":
            psutil.Process().cpu_affinity([0, 2, 4, 6])
        rows = []
        for cycle in args.turns:
            for model in args.families:
                if args.mode != "verify":
                    measure(args, model, cycle)
                for row in verify(args, model, cycle, extended=args.extended):
                    rows.append(row)
                    print(model, row["engine"], round(row["rate"], 2), round(row["p95"]), flush=True)
        if len(args.families) == len(FAMILIES) and len(args.turns) == 3:
            with tempfile.TemporaryDirectory(dir=args.out) as temp:
                report = Path(temp) / "rounds.csv"
                with report.open("w", newline="", encoding="utf8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
                report.replace(args.out / "rounds.csv")
