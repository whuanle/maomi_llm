"""Paired MLQA replay. Keep weights, text and output vectors in the local lab."""
import argparse
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import lab, models, read, root

ENV = dict(os.environ, DOTNET_ReadyToRun="0", DOTNET_TieredCompilation="0",
           DOTNET_PROCESSOR_COUNT="4", OPENBLAS_NUM_THREADS="1",
           TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
METRICS = ["qps", "p50_ms", "p95_ms", "cpu_ms", "load_ms", "first_ms", "peak_MiB"]


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def launch(args, name, workload, turn, version):
    target = args.output / name / workload / f"{version}-{turn}"
    target.mkdir(parents=True, exist_ok=True)
    mode, count = workload[:-1], workload[-1]
    env = ENV
    if version in ("base", "new"):
        rows = [("warm", text) for _, text in read(name, "warm")] + read(name, mode, turn)
        with (target / "input.tsv").open("w") as file:
            for key, text in rows:
                print(key, base64.b64encode(text.encode()).decode(), sep="\t", file=file)
        command = ["dotnet", getattr(args, version) / "Embedding.Cpu.dll", name,
                   root / name / "model.safetensors", target / "input.tsv",
                   count, count, target / "output", "55", "packed"]
    else:
        env = ENV | {"PYTHONPATH": str(lab / "py")}
        command = [args.reference_python, "-B", args.community / "embedding.py", "ref",
                   target, name, mode, str(turn), count, version]
    print(time.strftime("%H:%M:%S"), name, workload, turn, version, flush=True)
    with (target / "run.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    return target


def check(target, reference, workload, name, turn, version):
    with (target / "output.csv").open() as file:
        rows = list(csv.DictReader(file))
    size = len(rows)
    if size != (32 if workload.startswith("doc") else 100) or len({r["key"] for r in rows}) != size:
        raise ValueError(target)
    meta = [(r["key"], r["tokens"], r["truncated"].lower(), r["dim"]) for r in rows]
    data = (target / "output.bin").read_bytes()
    if len(data) != 4 * sum(int(r["dim"]) for r in rows):
        raise ValueError(target)
    max_error = 0.0
    if version == "base":
        reference.update(meta=meta, data=data)
    else:
        if meta != reference["meta"]:
            raise ValueError(f"Tokens or metadata differ: {target}")
        if version == "new" and data != reference["data"]:
            raise ValueError(f"FP32 bytes differ: {target}")
        if version != "new":
            import numpy as np
            expected = np.frombuffer(reference["data"], "<f4")
            max_error = float(np.abs(np.frombuffer(data, "<f4") - expected).max())
            if not max_error < 1e-5:
                raise ValueError(f"Reference mismatch: {target}")
    if version in ("base", "new"):
        with (target / "run.log").open() as file:
            summary = {k: float(v) for k, v in next(csv.DictReader(file)).items()}
    else:
        summary = json.loads((target / "summary.json").read_bytes())
    times = sorted(float(row["end"]) - float(row["start"]) for row in rows)
    return dict(model=name, workload=workload, turn=turn, version=version, count=size,
                qps=round(size * 1000 / summary["ms"], 5),
                p50_ms=round(times[math.ceil(.5 * size) - 1], 5),
                p95_ms=round(times[math.ceil(.95 * size) - 1], 5),
                cpu_ms=summary["cpu"] / size, load_ms=summary["loadMs"],
                first_ms=summary["first"], peak_MiB=summary["peak"],
                truncated=sum(r["truncated"].lower() == "true" for r in rows),
                max_abs=max_error, sha256=hashlib.sha256(data).hexdigest())


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["model"], row["workload"], row["version"]
        groups.setdefault(key, []).append(row)
    return [
        dict(model=model, workload=workload, version=version, runs=len(samples),
             **{key: round(median(float(r[key]) for r in samples), 5) for key in METRICS})
        for (model, workload, version), samples in groups.items()
    ]


def measure(args):
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    rounds = []
    for workload in args.workloads:
        for index in args.indices:
            name = models[index]
            versions = ["base", "new"]
            if workload == "query1" and args.community:
                versions.append("ov" if index == 2 else "ort")
            for turn in range(3):
                order = versions[turn % len(versions):] + versions[:turn % len(versions)]
                if args.reverse:
                    order.reverse()
                while True:
                    try:
                        args.lock.mkdir()
                        break
                    except FileExistsError:
                        time.sleep(0.5)
                try:
                    targets = {v: launch(args, name, workload, turn, v) for v in order}
                finally:
                    args.lock.rmdir()
                reference = {}
                for v in versions:
                    rounds.append(check(targets[v], reference, workload, name, turn, v))
                write(args.output / "rounds.csv", rounds)
            write(args.output / "medians.csv", summarize(rounds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("base", "new", "output", "lock"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--community", type=Path)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=[3, 0, 1, 2, 4, 5])
    parser.add_argument("--workloads", nargs="+", default=["query1", "query4", "doc4"])
    options = parser.parse_args()
    if options.community and not options.reference_python:
        parser.error("--community requires --reference-python")
    measure(options)
