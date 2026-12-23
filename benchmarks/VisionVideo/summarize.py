"""Reduce per-event logs, keeping each camera and trial as a separate row."""
import argparse
import csv
import json
import math
from pathlib import Path


def percentile(data, percent):
    if not data:
        return None
    return sorted(data)[math.ceil(len(data) * percent / 100) - 1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def camera_results(path):
    report = json.loads(path.read_text(encoding="utf8"))
    root = path.parent
    seconds = report["Seconds"]
    sent = {}
    if (root / "sent.csv").is_file():
        for row in read_csv(root / "sent.csv"):
            if row.get("sent_monotonic_ns"):
                key = int(row["channel"]), int(row["epoch"]), int(row["rtp_timestamp"])
                sent[key] = int(row["sent_monotonic_ns"])
    memory = read_csv(root / "memory.csv")
    for camera in report["Cameras"]:
        cam = camera["Id"]
        data = read_csv(root / f"frames-{cam}.csv")
        frames = [row for row in data if row["event"] == "Frame"]
        first_down = None
        recovery = []
        for item in data:
            if item["event"] == "Reconnecting" and first_down is None:
                first_down = float(item["seconds"])
            if item["event"] == "Frame" and first_down is not None:
                recovery.append(1000 * (float(item["seconds"]) - first_down))
                first_down = None
        stats = camera["Statistics"] or {}
        phases = camera["Phases"]
        decoded = phases["Decoded"]
        output = camera["Output"]
        selected = stats.get("FramesSelected", 0)
        active = [v for v in sent if v[0] == cam]
        age = []
        for event in frames:
            if not event["pts"] or not event["monotonic_ns"]:
                continue
            key = cam, int(event["epoch"]), int(event["pts"])
            if key in sent:
                age.append((int(event["monotonic_ns"]) - sent[key]) / 1e6)
        steady = [row for row in frames if float(row["seconds"]) >= 1]
        summary = dict(run=root.name, source=report["Parameters"]["--input"], camera=cam, seconds=seconds, nominal_fps=camera["NominalFps"],
                       opened_ms=camera["OpenedMs"], input_fps=len(active) / seconds if sent else None,
                       decode_fps=decoded / seconds, selected_fps=selected / seconds,
                       inferred_fps=phases.get("Inferred", stats.get("FramesInferred", output)) / seconds,
                       output_fps=output / seconds,
                       after_first_second_fps=len(steady) / (seconds - 1) if seconds > 1 else None,
                       coverage=output / decoded if decoded else None,
                       selected_coverage=output / selected if selected else None,
                       output=output, cpu_ms=report["CpuMs"], process_ms_per_output=report["CpuMs"] /
                       max(1, sum(c["Output"] for c in report["Cameras"])), allocated=report["Allocated"],
                       peak_bytes=report["PeakWorkingSet"], gc=report["Collections"],
                       start_bytes=int(memory[0]["working_set"]) if memory else None,
                       end_bytes=int(memory[-1]["working_set"]) if memory else None,
                       sent_matches=len(age), recovery_count=len(recovery),
                       error=camera["Error"], **phases, **stats)
        for metric in ("queue_ms", "processing_ms", "detect_ms", "age_ms", "recovery_ms", "sent_to_output_ms"):
            if metric == "recovery_ms":
                values = recovery
            elif metric == "sent_to_output_ms":
                values = age
            else:
                values = [float(row[metric]) for row in frames if row[metric]]
            for p in (50, 95, 99):
                summary[f"{metric}_p{p}"] = percentile(values, p)
        yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [row for summary in sorted(args.root.rglob("summary.json")) for row in camera_results(summary)]
    if not rows:
        raise RuntimeError("No completed camera runs")
    with (args.root / "cameras.csv").open("w", newline="", encoding="utf8") as file:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (args.root / "cameras.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(len(rows), "camera reports.", sum(1 for r in rows if r["error"]), "failed.")
