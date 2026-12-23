"""Aggregate ablation-t{threads}-m{MiB}-r{round} output directories from run.ps1."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def read_rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    summaries = []
    layers = defaultdict(list)
    hashes = {}
    for folder in sorted(root.glob("ablation-t*-m*-r*")):
        env = json.loads((folder / "environment.json").read_text(encoding="utf-8-sig"))
        threads, budget = env["threads"], env["budget_mib"]
        name = folder.name
        header = (folder / "run.log").read_text(encoding="utf-8-sig").splitlines()[0]
        stats = dict(field.split("=") for field in header.split())
        samples = read_rows(folder / "iterations.csv")
        warm = [row for row in samples if int(row["iteration"]) >= 0]
        timing = [float(row["wall_ms"]) for row in warm]
        parity = read_rows(folder / "parity.csv")
        key = (budget, env["model"], tuple(row["sha256"] for row in parity))
        actual = (folder / "hashes.txt").read_text().splitlines()
        if hashes.setdefault(key, actual) != actual:
            raise ValueError(f"Cross-run output mismatch for {name}")
        if len(warm) != env["repetitions"] or len(actual) != len(parity):
            raise ValueError(f"Incomplete measurements for {name}")
        summaries.append(dict(run=name, threads=threads, budget_mib=budget, **stats, samples=len(warm),
                              first_ms=samples[0]["wall_ms"], p50_ms=median(timing), mean_ms=mean(timing),
                              max_ms=max(timing), cpu_ms=mean(float(x["cpu_ms"]) for x in warm),
                              max_allocated=max(int(x["allocated_bytes"]) for x in warm),
                              max_working_set=max(int(x["working_set"]) for x in samples),
                              coord_max=max(float(x["box_max"]) for x in parity),
                              score_max=max(float(x["score_max"]) for x in parity),
                              coords_over_1e_3=sum(int(x["coords_over_1e_3"]) for x in parity),
                              crosses_025=sum(int(x["crosses_025"]) for x in parity)))
        for row in read_rows(folder / "layers.csv"):
            layers[threads, budget, row["name"]].append(row)
    if not summaries:
        raise ValueError("No ablation runs found")
    save(root / "ablation.csv", summaries)
    layer_stats = []
    for (threads, budget, name), rows in layers.items():
        values = dict(threads=threads, budget_mib=budget, name=name, samples=len(rows))
        for field in ("wall_ms", "worker_ms", "thread_cycles", "thread_cpu_ns"):
            if field in rows[0]:
                values[field] = median(float(x[field]) for x in rows)
        values["active_workers"] = median(float(x["worker_ms"]) / float(x["wall_ms"]) for x in rows)
        layer_stats.append(values)
    save(root / "ablation-layers.csv", layer_stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
