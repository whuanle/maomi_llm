"""Measure delivery jitter and output coverage for a single fixed-rate replay without reconnects."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from summarize import percentile, read_csv


def timeline(path):
    report = json.loads((path / "summary.json").read_text())
    camera, = report["Cameras"]
    target = int(report["Parameters"]["--fps"])
    fps = int(camera["NominalFps"])
    stats = camera["Statistics"]
    if stats["Reconnects"] or stats["ReconnectAttempts"] or not 0 < target <= fps:
        raise ValueError("Expected a continuous source with a fixed target FPS")
    outputs = [row for row in read_csv(path / "frames-0.csv") if row["event"] == "Frame"]
    by_frame = {int(row["sequence"]): row for row in outputs}
    sends = {int(row["frame"]): int(row["sent_monotonic_ns"]) / 1e6 for row in read_csv(path / "sent.csv")}
    if not all(int(row["pts"]) == round((key - 1) * 90000 / fps) for key, row in by_frame.items()):
        raise ValueError("Replay PTS alignment changed")
    selected = [n for n in range(1, stats["FramesRead"] + 1)
                if n == 1 or (n - 1) * target // fps > (n - 2) * target // fps]
    assert len(selected) == stats["FramesSelected"] and set(by_frame).issubset(selected)
    delays = {n: sends[n] - sends[n - 1] for n in sends if n > 1}
    rows = defaultdict(lambda: dict(selected=0, output=0, dropped=0))
    missing = []
    previous = None
    ages = defaultdict(list)
    for n in selected:
        second = (n - 1) // fps
        row = rows[second]
        row["selected"] += 1
        result = by_frame.get(n)
        if result:
            row["output"] += 1
            ages[second].append(int(result["monotonic_ns"]) / 1e6 - sends[n])
            previous = result
        else:
            row["dropped"] += 1
            missing.append(dict(frame=n, second=second, send_gap_ms=delays.get(n),
                                max_nearby_gap_ms=max(delays.get(j, 0) for j in range(n - 3, n + 4)),
                                preceding_processing_ms=float(previous["processing_ms"]) if previous else None))
    memory = read_csv(path / "memory.csv")
    previous_seconds = previous_cpu = 0
    for sample in memory:
        t, cpu = float(sample["seconds"]), float(sample["cpu_ms"])
        row = rows[int(t)]
        row["working_set_mib"] = int(sample["working_set"]) / 2**20
        row["cpu_cores"] = (cpu - previous_cpu) / max(1, 1000 * (t - previous_seconds))
        previous_seconds, previous_cpu = t, cpu
    for second, row in rows.items():
        row.update(second=second, p95_ms=percentile(ages[second], 95))
    for name, data in (("timeline", [rows[k] for k in sorted(rows)]), ("missing", missing)):
        if data:
            with (path / f"{name}.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
                writer.writeheader()
                writer.writerows(data)
    period = 1000 / target
    result = dict(sends=len(sends), gaps_p95=percentile(delays.values(), 95),
                  gaps_p99=percentile(delays.values(), 99), gaps_max=max(delays.values()),
                  gaps_above_50ms=sum(gap > 50 for gap in delays.values()),
                  missing=len(missing), startup_missing=sum(m["second"] == 0 for m in missing),
                  following_slow_output=sum((m["preceding_processing_ms"] or 0) > period for m in missing),
                  near_gap_above_50ms=sum(m["max_nearby_gap_ms"] > 50 for m in missing),
                  worst_second=max(r["dropped"] for r in rows.values()),
                  secs_with_missing=sum(r["dropped"] > 0 for r in rows.values()))
    (path / "timeline.json").write_text(json.dumps(result, indent=2))
    print(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        timeline(run)
