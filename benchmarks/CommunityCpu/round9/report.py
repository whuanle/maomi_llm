"""Audit the paired translation and detector runs from the Windows lab."""
import csv
import json
from pathlib import Path
import statistics
import sys

from scheduling import check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
from aggregate import FAMILIES, LAB, aggregate, metrics, save, translation, translation_runs, vision

ROOT = LAB / "r9"
WIN = ROOT / "win"
LINUX = ROOT / "linux"


def windows_tail(root=ROOT):
    # Use exactly the same long sentences in each engine. The main audit first
    # verifies all generated lengths and IDs against the frozen translations.
    for turn in range(3):
        for _, engine, trial, folder in translation_runs("win", "m2m100", turn, root, "mt9", include_pairs=False):
            path, = [p for p in folder.rglob("*.json") if p.name != "command.json"]
            rows = json.loads(path.read_bytes())["results"]
            ordered = sorted(rows, key=lambda r: r["ms"])
            long_rows = [r for r in rows if r["output"]["generated"] > 40]
            yield dict(engine=engine, turn=trial, p95_ms=ordered[94]["ms"], p99_ms=ordered[98]["ms"],
                       long_count=len(long_rows), long_median_ms=statistics.median(r["ms"] for r in long_rows),
                       long_in_slowest_ten=sum(r["output"]["generated"] > 40 for r in ordered[-10:]))


def tensor_checks(win=WIN, linux=LINUX):
    counts = {"input": 3 * 640 * 640, "output": 84 * 8400}
    for platform in (win, linux):
        with (platform / "tensors.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = {(turn, kind) for turn in range(3) for kind in counts}
        for row in rows:
            kind = row["tensor"]
            expected.remove((int(row["turn"]), kind))
            if (int(row["images"]) != 100 or int(row["exact_floats"]) != 100 * counts[kind]
                    or len(bytes.fromhex(row["sha256"])) != 32):
                raise ValueError(row)
            yield dict(platform=platform.name, **row)
        if expected:
            raise ValueError(expected)


def scheduling():
    for platform in (WIN, LINUX):
        for turn in range(3):
            reference = (WIN / "candidate" / f"m2m100-{turn}" / "filtered" if platform == WIN else
                         LINUX / "mt9/m2m100" / f"candidate-{turn}")
            for layout in ("default", "pool"):
                folder = platform / "scheduling" / f"{layout}-{turn}"
                s = check(folder, reference, layout)
                rows = json.loads((folder / "results.json").read_bytes())["results"]
                yield metrics(f"{platform.name}/scheduling/m2m100", layout, str(turn), [r["ms"] for r in rows],
                              s["seconds"], s["cpuMs"], s["peak"], s["loadMs"], s["firstMs"], s["success"])


def memory_probes():
    for family in FAMILIES:
        previous = LINUX / "mt9" / family / "candidate-0/results.json"
        reference = json.loads(previous.read_bytes())
        for variant in ("base", "kv", "vocab"):
            path = LINUX / "probe" / variant / family / "results.json"
            data = json.loads(path.read_bytes())
            s = data["summary"]
            for field in ("family", "path", "clients", "workers", "layout", "affinity", "cores", "beam", "adapter"):
                if s[field] != reference["summary"][field]:
                    raise ValueError((path, field))
            if s["success"] != 100 or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
                raise ValueError(path)
            for row, old in zip(data["results"], reference["results"], strict=True):
                if row["id"] != old["id"] or row["output"] != old["output"] or row["status"] != "ok":
                    raise ValueError((path, row["id"]))
            yield dict(family=family, variant=variant, exact=s["success"], load_ms=s["loadMs"],
                       loaded_mib=s["loaded"]/2**20, peak_mib=s["peak"]/2**20,
                       allocated_mib=s["allocatedBytes"]/2**20, assembly=s["assembly"])


def main():
    verified, memory, boxes = [], [], []
    three, six = [], []
    for row in translation(verified, ROOT, linux_folder="mt9", memory=memory, pair_names=None):
        target = six if row["workload"] == "win/m2m100" else three
        target.append(row)
    six.extend(vision(boxes, "win", [WIN / "yolo/batch1", WIN / "yolo/batch2"]))
    six.extend(vision(boxes, "linux", [LINUX / name / "yolo" for name in ("measured", "reverse")]))
    three.extend(scheduling())
    trials = three + six
    summary = aggregate(three) + aggregate(six, "012345")
    tail = list(windows_tail())
    tensors = list(tensor_checks())
    probes = list(memory_probes())
    if len(trials) != 111 or len(summary) != 28 or len(tail) != 18 or any(r["n"] != 100 for r in trials):
        raise ValueError("Incomplete R9 run")
    save(HERE / "rounds.csv", trials)
    save(HERE / "medians.csv", summary)
    save(HERE / "translation.csv", verified)
    save(HERE / "process-memory.csv", memory)
    save(HERE / "windows-tail.csv", tail)
    save(HERE / "yolo.csv", boxes)
    save(HERE / "tensors.csv", tensors)
    save(HERE / "memory-probes.csv", probes)
    print(len(trials), sum(row["n"] for row in trials))


if __name__ == "__main__":
    main()
