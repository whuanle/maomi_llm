"""Summarize the raw MiniLM samples or compare two stress results (stdlib only)."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(path):
    timings = defaultdict(lambda: defaultdict(list))
    hashes = defaultdict(set)
    for row in records(path):
        case = row["case"]
        tag = row["run"].rstrip("0123456789")
        if tag == "R":
            hashes[case].add(row["ref_sha256"])
        else:
            if not (int(row["allocated"]) == 0 and float(row["maxabs"]) <= 0.001
                    and float(row["min_cos"]) > .99999 and (case != "retrieval" or int(row["top1"]) == 12)):
                raise ValueError(f"Failed checks for {case} {tag}")
        timings[case][tag].extend(float(row[f"ms{i}"]) for i in range(1, 4))

    print("case,A_ms,B_ms,C_ms,ORT_ms,A_over_C,C_over_ORT")
    for case, runs in timings.items():
        if len(hashes[case]) != 1 or "" in hashes[case]:
            raise ValueError(f"Reference hash mismatch for {case}")
        a, b, c, r = (statistics.median(runs[tag]) for tag in "ABCR")
        print(f"{case},{a:.4f},{b:.4f},{c:.4f},{r:.4f},{a/c:.4f},{c/r:.4f}")


def stress(before, after):
    def load(path):
        rows = records(path)
        elapsed, = {float(row["total_wall_s"]) for row in rows}
        count = sum(int(row["runs"]) for row in rows)
        print(f"{path}: {count} calls, {elapsed:.4f} s, {count/elapsed:.2f} calls/s")
        return {row["case"]: row for row in rows}

    a, b = load(before), load(after)
    if a.keys() != b.keys():
        raise ValueError("Different cases")
    print("case,p50_before,p50_after,p95_before,p95_after,max_before,max_after")
    for case, row in a.items():
        if any(row[k] != b[case][k] for k in ("runs", "peak_compute")):
            raise ValueError(f"Different workload for {case}")
        print(case, *(r[k] for k in ("p50_ms", "p95_ms", "max_ms") for r in (row, b[case])), sep=",")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        summarize(sys.argv[1])
    elif len(sys.argv) == 3:
        stress(*sys.argv[1:])
    else:
        raise SystemExit("Expected samples.csv or two stress CSV files.")
