"""Audit the AB BA runs and same-input compact runs, or launch one compact run."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from replay import audit, verify_trace
from audit import GOLD, WEIGHT_SHA, digest, manifest, require, summarize, validate

DEFAULT_SEED = 20261228


def config_name(seed):
    return "compact.json" if seed == DEFAULT_SEED else f"{seed}.compact.config.json"


def run(folder, driver, weights, seed=DEFAULT_SEED):
    import psutil

    cpus = psutil.Process().cpu_affinity()
    require(cpus == [16, 17, 18, 19], "CPU affinity")
    require(not (folder / f"{seed}.compact.json").exists(), "use a fresh candidate path")
    with weights.open("rb") as checkpoint:
        require(
            hashlib.file_digest(checkpoint, "sha256").hexdigest() == WEIGHT_SHA,
            "weights",
        )
    cases = folder / f"{seed}.dev.jsonl"
    warm = folder / f"{seed}.warmup.jsonl"
    require(
        cases.read_bytes() == manifest("dev", 8, seed)
        and warm.read_bytes() == manifest("warmup", 3, seed),
        "same input and warmup",
    )
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    print(time.strftime("%H:%M:%S"), seed, "compact", file=sys.stderr, flush=True)
    raw = subprocess.check_output(
        ["dotnet", driver, weights, cases, warm, "compact", "8"], env=env, timeout=1800
    ).replace(b"\r\n", b"\n")
    (folder / f"{seed}.compact.json").write_bytes(raw)
    config = dict(
        cpus=cpus,
        seed=seed,
        clients=8,
        weight=WEIGHT_SHA,
        driver=digest(driver.read_bytes()),
        assembly=digest(
            (
                driver.parent / "Maomi.LLM.Runtime.Translation.IndexTranslate.dll"
            ).read_bytes()
        ),
        manifest=digest(cases.read_bytes()),
        warmup=digest(warm.read_bytes()),
        sha256=digest(raw),
    )
    (folder / config_name(seed)).write_text(json.dumps(config, indent=2) + "\n", "utf8")


def results(folder, seed=DEFAULT_SEED):
    traces = audit(folder)
    stats = validate(folder)
    require(
        any(
            r["seed"] == seed and r["policy"] == "rolling" and r["count"] == 40
            for r in stats
        ),
        "missing matched run",
    )
    config = json.loads((folder / config_name(seed)).read_bytes())
    raw = (folder / f"{seed}.compact.json").read_bytes()
    corpus = manifest("dev", 8, seed)
    require(
        config["seed"] == seed
        and config["cpus"] == [16, 17, 18, 19]
        and config["clients"] == 8
        and config["weight"] == WEIGHT_SHA
        and config["manifest"] == digest(corpus)
        and config["warmup"] == digest(manifest("warmup", 3, seed))
        and config["sha256"] == digest(raw),
        "compact provenance",
    )
    gold = {
        r["id"]: r["output"]
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    report = json.loads(raw)
    cases = [json.loads(line) for line in corpus.splitlines()]
    stats.append(dict(seed=seed, **summarize(report, cases, gold, "compact", 8)))
    traces.extend(
        dict(seed=seed, policy="compact", window=i, **w)
        for i, w in enumerate(verify_trace(report), 1)
    )
    return stats, traces


def combined(folder, stats):
    """Summarize only the two counterbalanced policies, excluding later screens."""
    summary = []
    for policy in ("fifo", "rolling"):
        measurements = [
            json.loads((folder / f'{r["seed"]}.{policy}.json').read_bytes())
            for r in stats
            if r["policy"] == policy
        ]
        rows = [r for run in measurements for r in run["results"]]
        n = len(rows)
        wall = sum(run["seconds"] for run in measurements)
        cpu = sum(run["cpuMs"] for run in measurements)
        summary.append(
            dict(
                policy=policy,
                count=n,
                rps=n / wall,
                p95=sorted(r["received"] - r["sent"] for r in rows)[
                    math.ceil(n * 0.95) - 1
                ],
                cpuMs=cpu / n,
                cores=cpu / (1000 * wall),
                steps=sum(run["steps"] for run in measurements),
            )
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", nargs=2, type=Path, metavar=("DRIVER", "WEIGHTS"))
    parser.add_argument("--seed", type=int, choices=(20261227, DEFAULT_SEED))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--windows", action="store_true")
    mode.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    chosen = DEFAULT_SEED if args.seed is None else args.seed
    if args.run:
        audit(args.folder)
        run(args.folder, *args.run, seed=chosen)
    stats, traces = results(args.folder, chosen)
    if args.seed is None and (args.folder / config_name(20261227)).exists():
        extra, windows = results(args.folder, 20261227)
        stats.extend(r for r in extra if r["policy"] == "compact")
        traces.extend(r for r in windows if r["policy"] == "compact")
    rows = traces if args.windows else stats
    if args.combined:
        rows = combined(args.folder, stats)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
