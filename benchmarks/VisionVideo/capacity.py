"""Summarize live trials, preserving the slowest camera and the worst tail."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def aggregate(root, cameras=None):
    grouped = defaultdict(list)
    if cameras is None:
        cameras = json.loads((root / "cameras.json").read_text())
    for row in cameras:
        if "FramesSelected" in row and row["input_fps"] is not None:
            grouped[row["run"]].append(row)
    for run, rows in sorted(grouped.items()):
        cmd = json.loads((root / run / "command.json").read_text())["command"]
        target = float(cmd[cmd.index("--fps") + 1])
        steady = [r["after_first_second_fps"] or 0 for r in rows]
        row = rows[0]
        yield dict(run=run, cameras=len(rows), target=target, seconds=row["seconds"],
                   input_fps=sum(r["input_fps"] or 0 for r in rows),
                   decoded_fps=sum(r["decode_fps"] for r in rows),
                   total_fps=sum(r["output_fps"] for r in rows),
                   steady_fps=sum(steady), slowest=min(steady), fastest=max(steady),
                   fairness=sum(steady)**2 / (len(rows) * sum(x * x for x in steady) or 1),
                   coverage=sum(r["output"] for r in rows) / max(1, sum(r["Decoded"] for r in rows)),
                   selected_coverage=sum(r["output"] for r in rows) /
                                     max(1, sum(r["FramesSelected"] for r in rows)),
                   rate=sum(r["FramesDroppedByRate"] for r in rows),
                   queue=sum(r["FramesDroppedByQueue"] for r in rows),
                   expired=sum(r["FramesDroppedByAge"] for r in rows),
                   reconnect=sum(r["FramesDroppedByReconnect"] for r in rows),
                   unmatched=sum(r["output"] - r["sent_matches"] for r in rows),
                   errors=sum(r["error"] is not None or r["CurrentOwnedBytes"] != 0 for r in rows),
                   age_p95=max(r["age_ms_p95"] or 0 for r in rows),
                   latency_p95=max(r["sent_to_output_ms_p95"] or 0 for r in rows),
                   latency_p99=max(r["sent_to_output_ms_p99"] or 0 for r in rows),
                   cpu_cores=row["cpu_ms"] / (1000 * row["seconds"]),
                   peak_mib=row["peak_bytes"] / (1024 * 1024))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        results = list(aggregate(root))
        if not results:
            parser.error(f"No completed RTSP detection trials in {root}")
        with (root / "capacity.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        settings = defaultdict(list)
        for result in results:
            settings[result["run"].rsplit("-r", 1)[0]].append(result)
        for name, trials in settings.items():
            print(root.name, name, "rounds", len(trials), "median", *(
                f"{k}={median(r[k] for r in trials):.3f}" for k in (
                    "total_fps", "steady_fps", "slowest", "coverage", "selected_coverage",
                    "queue", "expired", "age_p95", "latency_p95", "latency_p99", "cpu_cores", "peak_mib")),
                "all rounds", "min_fps", round(min(r["slowest"] for r in trials), 2),
                "max_p95", round(max(r["latency_p95"] for r in trials), 2),
                "unmatched", sum(r["unmatched"] for r in trials), "errors", sum(r["errors"] for r in trials))
