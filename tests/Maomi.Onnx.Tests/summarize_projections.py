"""Check the round-six sample matrix and print the medians using only the standard library."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def forward(path):
    samples = defaultdict(lambda: defaultdict(list))
    hashes = defaultdict(set)
    sizes = defaultdict(set)
    seen = set()
    for row in read(path):
        key = row["model"], row["case"], row["batch"], row["length"]
        run = row["run"]
        if (key, run) in seen:
            raise ValueError(f"Duplicate {key} {run}")
        seen.add((key, run))
        if run.startswith("R"):
            tag = "R"
            hashes[key].add(row["ref_sha256"])
        else:
            tag = run[:-1]
            sizes[key].add(int(row["workspace"]))
            if not (int(row["allocated"]) == 0 and float(row["maxabs"]) <= .001 and
                    float(row["min_cos"]) > .99999 and (row["case"] != "retrieval" or int(row["top1"]) == 12)):
                raise ValueError(f"Incorrect inference {key} {run}")
        times = [float(row[f"ms{i}"]) for i in range(1, 4)]
        if not all(math.isfinite(x) and x > 0 for x in times):
            raise ValueError(f"Invalid timing {key} {run}")
        samples[key][tag].extend(times)
    if len(samples) != 10:
        raise ValueError("Expected five shapes per encoder.")
    print("model,case,batch,length,A_ms,B_ms,R_ms,directA_ms,directB_ms,aotA_ms,aotB_ms,reduction_pct,B_over_R")
    for key, runs in samples.items():
        if len(hashes[key]) != 1 or "" in hashes[key] or len(sizes[key]) != 1:
            raise ValueError(f"Changed reference or workspace {key}")
        groups = ["A", "B", "R", "directA", "directB", "aotA", "aotB"]
        if [len(runs[g]) for g in groups] != [12, 12, 12, 18, 18, 6, 6]:
            raise ValueError(f"Incomplete timing groups {key}")
        times = [statistics.median(runs[g]) for g in groups]
        a, b, r = times[:3]
        print(*key, *(f"{v:.4f}" for v in times), f"{100*(1-b/a):.2f}", f"{b/r:.3f}", sep=",")


def projections(path):
    samples = defaultdict(dict)
    for row in read(path):
        key = row["rows"], row["k"], row["n"], row["packed"]
        run = row["run"]
        us = float(row["median_us"])
        if int(row["allocated"]) or run in samples[key] or not (us > 0 and math.isfinite(us)):
            raise ValueError(f"Unexpected projection result {key} {run}")
        samples[key][run] = us
    if len(samples) != 72:
        raise ValueError("Incomplete projection matrix.")
    print("rows,k,n,packed,A_us,B_us,reduction_pct")
    for key, runs in samples.items():
        if set(runs) != {"A1", "B1", "B2", "A2", "aot"}:
            raise ValueError(f"Incomplete runs {key}")
        a, b = (statistics.mean([runs[g + "1"], runs[g + "2"]]) for g in "AB")
        print(*key, f"{a:.3f}", f"{b:.3f}", f"{100*(1-b/a):.2f}", sep=",")


def paired(path, short):
    samples = defaultdict(dict)
    key_name, index, metric, processes, count, skip = (
        ("weights", "iteration", "ms", 4, 40, 10) if short else
        ("case", "round", "total_ms", 2, 2, 0))
    for row in read(path):
        group = samples[row[key_name]]
        key = row["run"], int(row[index])
        ms = float(row[metric])
        if key in group or not (math.isfinite(ms) and ms > 0):
            raise ValueError(f"Invalid {path.name} sample {key}")
        if not short and not (int(row["top1"]) == 12 and float(row["min_cos"]) > .99999):
            raise ValueError(f"Incorrect retrieval {key}")
        group[key] = ms
    expected = {(tag + str(p), i) for tag in "AB" for p in range(1, processes + 1)
                for i in range(1, count + 1)}
    cases = {"direct", "packed"} if short else {
        "onnx_by_role", "onnx_mixed", "onnx_serial", "onnx_wide", "native_serial"}
    if set(samples) != cases:
        raise ValueError(f"Unexpected cases in {path.name}")
    print(f"{key_name},A_ms,B_ms,reduction_pct")
    for name, group in samples.items():
        if set(group) != expected:
            raise ValueError(f"Incomplete {path.name} group {name}")
        a, b = (statistics.median(ms for (run, i), ms in group.items()
                                  if run.startswith(tag) and i > skip) for tag in "AB")
        print(f"{name},{a:.4f},{b:.4f},{100*(1-b/a):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    forward(folder / "samples.csv")
    projections(folder / "projections.csv")
    paired(folder / "short.csv", short=True)
    paired(folder / "text.csv", short=False)
