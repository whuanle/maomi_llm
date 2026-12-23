"""Compare FIFO, nearest-length peers, and priority for requests that waited through two batches."""
import argparse
from collections import Counter
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile

import psutil

from batch import HERE, LAB, WEIGHTS
from batch_result import normalize

DATA = HERE.parent / "reference/data"
RESULTS = HERE / "results/length-policy"
POLICIES = ("fifo", "nearest", "aged")


def execute(driver, manifest, lines, policy, cycle):
    env = dict(os.environ, TRANSLATION_CPU_MASK="1280", DECODER_POLICY=policy, DECODER_CLIENTS="8",
               DECODER_QUEUE="1", DECODER_DIRECTION="en-zh", DOTNET_TieredCompilation="0",
               DECODER_WARMUP_FILE=str(DATA / "warmup.en-zh.jsonl"))
    command = ["dotnet", driver, "IndexTranslate", WEIGHTS["index"], "2", "1", manifest]
    raw = subprocess.check_output(command, env=env)
    report = normalize(raw, 8, cycle, driver, "IndexTranslate", manifest, lines)
    report["summary"]["driver"] = hashlib.sha256(driver.read_bytes()).hexdigest()
    return report


def validate(report, lines, policy, cycle):
    summary = report["summary"]
    assert summary["metadata"]["permits"] == 2 and summary["metadata"]["mask"] == "1280"
    assert summary["count"] == summary["success"] == len(lines) == 40
    assert summary["clients"] == 8 and summary["cycle"] == cycle and report["policy"] == policy
    assert summary["manifest"] == hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    assert len(report["decisions"]) == summary["batches"]
    rows = report["results"]
    lengths = report["lengths"]
    for row, line, length in zip(rows, lines, lengths, strict=True):
        assert row["status"] == "ok" and row["id"] == json.loads(line)["id"]
        assert row["output"]["inputTokens"] == length <= 512
        assert row["output"]["ids"][-1] in (248044, 248046) and not row["output"]["limit"]
    unseen = set(range(len(lines)))
    waits = Counter()
    for decision in report["decisions"]:
        ready = decision["available"]
        assert ready == sorted(unseen)[:len(ready)] and 1 <= len(ready) <= 8
        ordered = ready
        if policy == "nearest":
            ordered = sorted(ready, key=lambda i: abs(lengths[i] - lengths[ready[0]]))
        if policy == "aged":
            ordered = sorted(ready, key=lambda i: -1 if waits[i] >= 2 else abs(lengths[i] - lengths[ready[0]]))
        chosen = decision["selected"]
        assert chosen == ordered[:3] and chosen[0] == ready[0]
        assert all(rows[i]["batch"] == decision["batch"] and rows[i]["size"] == len(chosen) for i in chosen)
        waits.update(set(ready) - set(chosen))
        unseen.difference_update(chosen)
    assert not unseen and max(waits.values(), default=0) <= 7
    return max(waits.values(), default=0)


def metrics(report, max_skips):
    rows = report["results"]
    summary = report["summary"]
    short = [r for r in rows if r["group"] == "q1"]
    assert len(short) == 8

    def p95(values):
        values = sorted(values)
        return values[ceil(len(values) * 0.95) - 1]

    gaps = []
    for decision in report["decisions"]:
        members = [rows[i] for i in decision["selected"]]
        steps = max(r["output"]["generated"] for r in members)
        gaps.extend(steps - r["output"]["generated"] for r in members if r["group"] == "q1")
    return dict(rate=summary["rate"], p95=summary["p95"], queueP95=p95(r["queueMs"] for r in rows),
                shortP95=p95(r["ms"] for r in short), shortQueueP95=p95(r["queueMs"] for r in short),
                shortServiceP95=p95(r["ms"] - r["queueMs"] for r in short),
                shortRemainingMedian=median(gaps), maxSkips=max_skips,
                cpuMsPerSuccess=summary["cpuMs"] / len(rows), peak=summary["peak"])


def compare(driver, scratch):
    totals = {policy: [] for policy in POLICIES}
    reference = None
    assembly = None
    drivers = {}
    paired = POLICIES[:2]
    schedule = [(cycle, paired if cycle % 2 == 0 else paired[::-1]) for cycle in range(3)]
    schedule.extend((cycle, ("aged",)) for cycle in range(3))
    for cycle, policies in schedule:
        lines = (DATA / "tune.en-zh.jsonl").read_text(encoding="utf8").splitlines()
        random.Random(20261223 + cycle).shuffle(lines)
        manifest = scratch / "requests.jsonl"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
        for policy in policies:
            path = RESULTS / f"index.{policy}.r{cycle}.json"
            if not path.exists():
                print("starting", path.name, flush=True)
                result = execute(driver, manifest, lines, policy, cycle)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
                tmp.replace(path)
            report = json.loads(path.read_bytes())
            max_skips = validate(report, lines, policy, cycle)
            outputs = {row["id"]: row["output"] for row in report["results"]}
            driver_hash = report["summary"]["driver"]
            driver_group = "followup" if policy == "aged" else "paired"
            assert drivers.setdefault(driver_group, driver_hash) == driver_hash
            if reference is None:
                reference, assembly = outputs, report["summary"]["assembly"]
            assert outputs == reference and report["summary"]["assembly"] == assembly
            stats = metrics(report, max_skips)
            print(path.name, stats, flush=True)
            totals[policy].append(stats)
    return {policy: dict(rounds=runs, medians={key: median(r[key] for r in runs) for key in runs[0]})
            for policy, runs in totals.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, default=LAB / "decoder/length-measured/Decoder.dll")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([8, 10])
    RESULTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        data = compare(args.driver, Path(directory))
    (RESULTS / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n")
