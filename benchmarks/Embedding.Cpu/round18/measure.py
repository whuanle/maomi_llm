"""Run paired Windows loader checks, varying only EngineOptions.EnableModelReadAhead."""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round17 import startup as previous  # noqa: E402

r14 = previous.r14
MODES = ("verify", "mapped", "fp32", "gguf")
TAGS = ("serial", "ahead")
CORE = "Maomi.LLM.Runtime.dll"


def schedule():
    for run in range(3):
        for i, mode in enumerate(MODES):
            for j, model in enumerate(previous.MODELS):
                for tag in TAGS[::(-1 if (i + j + run) % 2 else 1)]:
                    yield model, mode, run, tag


def measure(args):
    previous.previous.check_cache(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    app = args.probe / previous.APP
    with (args.output / "startup.jsonl").open("x", encoding="ascii", newline="\n") as out:
        for model, mode, index, tag in schedule():
            hashes = r14.app_hashes(app)
            hashes[CORE] = sha256((args.probe / CORE).read_bytes()).hexdigest()
            raw = subprocess.check_output(["dotnet", app, args.models, args.gguf, args.cache, args.inputs,
                                           model, mode, str(tag == "ahead")], env=dict(os.environ, **r14.ENV), text=True)
            rows = list(csv.DictReader(raw.splitlines()))
            print(json.dumps(dict(model=model, mode=mode, run=index, tag=tag, hashes=hashes, rows=rows)),
                  file=out, flush=True)
            print(model, mode, index, tag, *(x["ms"] for x in rows), flush=True)
    previous.previous.check_cache(args.cache)


def summarize(folder, collect=False):
    records = [json.loads(x) for x in (folder / "startup.jsonl").read_bytes().splitlines()]
    gold = {}
    for line in (previous.HERE / "startup.jsonl").read_bytes().splitlines():
        old = json.loads(line)
        if old["mode"] != "components" and old["tag"] == "new":
            gold[old["model"], old["mode"]] = old["rows"][1]["sha256"]
    runs, budgets = {}, {}
    hashes = records[0]["hashes"]
    if set(hashes) != {previous.APP, r14.DLL, CORE} or not all(map(r14.valid_digest, hashes.values())):
        raise ValueError("Invalid assembly digest")
    for job, item in zip(schedule(), records, strict=True):
        model, mode, index, tag = job
        if tuple(item[k] for k in ("model", "mode", "run", "tag")) != job or item["hashes"] != hashes:
            raise ValueError(job)
        phases = ("verify",) if mode == "verify" else ("load", "first")
        metrics = {}
        for phase, row in zip(phases, item["rows"], strict=True):
            ms, cpu = float(row["ms"]), float(row["cpuMs"])
            alloc, private, budget = (int(row[k]) for k in ("allocated", "privateBytes", "controlled"))
            if (row["phase"] != phase or not 0 < ms < math.inf or not 0 < cpu < math.inf or min(alloc, private) <= 0
                    or (budget != 0 if mode == "verify" else budget <= 0)
                    or budgets.setdefault((model, mode, phase), budget) != budget):
                raise ValueError(row)
            if phase == "first":
                if row["sha256"] != gold[model, mode]:
                    raise ValueError("First document differs from round 17")
                metrics.update(firstMs=ms, totalMs=metrics["loadMs"] + ms, totalCpuMs=metrics["cpuMs"] + cpu)
            else:
                if row["sha256"]:
                    raise ValueError(row)
                metrics[phase + "Ms"] = ms
                metrics.update(cpuMs=cpu, allocatedBytes=alloc, privateMiB=private / 2**20)
        runs.setdefault((model, mode, tag), []).append(metrics)
    rows = []
    for model in previous.MODELS:
        for mode in MODES:
            a, b = (runs[model, mode, tag] for tag in TAGS)
            for key in a[0]:
                old, new = (median(x[key] for x in series) for series in (a, b))
                rows.append(dict(model=model, mode=mode, metric=key, serial=round(old, 4), ahead=round(new, 4),
                                 changePct=round(100 * (new / old - 1), 2),
                                 lower=sum(y[key] < x[key] for x, y in zip(a, b, strict=True))))
    path = folder / "startup.csv"
    if collect:
        path.write_bytes(r14.csv_bytes(rows))
    if path.read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(rows):
        raise ValueError("Startup summary drift")
    print("PASS", len(records), "processes, 36 first-document digests match round 17")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--probe", type=Path, default=HERE / "probe/bin/Release/net11.0")
    parser.add_argument("--inputs", type=Path, default=r14.WORK / "inputs")
    parser.add_argument("--cache", type=Path, default=previous.previous.WORK / "final-cache")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--gguf", type=Path, default=Path("G:/models/maomi-bench"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.run:
        measure(args)
    summarize(args.output, collect=args.run)
