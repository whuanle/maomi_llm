"""Validate request ordering, generated tokens, statuses and timings before aggregation."""
import csv
import json
import math
from pathlib import Path
import sys
from statistics import median

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "reference"
sys.path.insert(0, str(REF))
from score import audit, index_report, compare


def inspect(paths, split, direction, cycle):
    corpus = REF / f"data/{split}.{direction}.jsonl"
    rows = [json.loads(line) for line in corpus.read_bytes().splitlines()]
    manifest = {item["id"]: item for item in rows}
    baseline = None
    for path in paths:
        result = index_report(path, manifest, cycle)
        if baseline is None:
            baseline = result
        comparison = compare(baseline, result, manifest)
        if comparison["mismatches"]:
            raise ValueError((path, comparison["mismatches"][:1]))
        report = json.loads(path.read_bytes())["summary"]
        if report["affinity"] != 85 or report["cores"] != 4:
            raise ValueError(f"Incorrect affinity or CPU budget in {path}")
        if report.get("remainingBudget", 0) or report.get("permits", 0) > 4 or max(report.get("permitPeaks", [0])) > 4:
            raise ValueError(path)
        if split in ("dev", "tune") and report["success"] != len(rows):
            raise ValueError(path)
        if abs(report["success"] / report["seconds"] - report["rate"]) > 1e-7:
            raise ValueError(path)
        times = sorted(row["ms"] for row in result.values() if row["status"] == "ok")
        if abs(times[math.ceil(0.95 * len(times)) - 1] - report["p95"]) > 1e-6:
            raise ValueError(f"P95 mismatch in {path}")
        if report["family"] != "qingyi" and any(not x["output"]["ids"] for x in result.values()):
            raise ValueError(f"Missing generated IDs in {path}")
        yield dict(file=path.relative_to(ROOT).as_posix(), model=report["family"], direction=direction,
                   split=split, cycle=cycle, clients=report["clients"], sessions=report.get("workers", ""),
                   method=report.get("adapter", report.get("engine", path.stem.split(".")[-1])),
                   count=len(rows), matched=comparison["matchingRows"], success=report["success"],
                   rate=report["rate"], p95=report["p95"], cpuMs=report["cpuMs"]/len(rows),
                   peakMiB=report["peak"]/2**20, allocatedBytes=report.get("allocatedBytes", ""),
                   budgetPeak=report.get("budgetPeak", ""), assembly=report["assembly"])


def collect():
    for family in ("small100", "m2m100"):
        for i in range(3):
            paths = [ROOT / "native" / f"{family}.en-zh.dev100.b1.c8.w8.r{i}.{version}.json"
                     for version in ("r2packed", "r2batch")]
            paths.append(ROOT / "ct2/dev" / f"{family}.float32.dev.en-zh.100.batch8.w1x4.c8.r{i}.json")
            yield from inspect(paths, "dev", "en-zh", i)
        for folder in ["pilot", "scale"]:
            for path in sorted((ROOT / folder).glob(f"{family}.*.json")):
                if path.stem.split(".")[-1] not in ("r2base", "r2control"):
                    continue
                paths = sorted(path.parent.glob(path.stem.rsplit(".", 1)[0] + ".*.json"))
                if len(paths) != (3 if folder == "pilot" else 2):
                    raise ValueError(f"Missing comparison for {path}")
                yield from inspect(paths, "tune", "en-zh", 0)
    for first in sorted((ROOT / "qingyi").glob("*.r2base.json")):
        _, direction, split, _, _, cycle, _ = first.stem.split(".")
        paths = sorted(first.parent.glob(first.stem.rsplit(".", 1)[0] + ".*.json"))
        yield from inspect(paths, split, direction, int(cycle[1:]))


def quality():
    for family, direction in [("small100", "en-zh"), ("small100", "zh-en"),
                              ("m2m100", "en-zh"), ("m2m100", "zh-en")]:
        path = ROOT / "quality" / f"{family}.{direction}.devtest.r2final.json"
        meta = json.loads(path.read_bytes())["summary"]
        if meta["adapter"] != "BatchedAdapter" or meta["remainingBudget"] or meta["count"] != 1012:
            raise ValueError(path)
        baseline = ROOT.parent / "encoder/quality" / f"{family}.{direction}.devtest.check.json"
        result = audit(REF / f"data/devtest.{direction}.jsonl", [baseline, path], 0)
        comparison = result["comparisons"][0]
        if comparison["differences"].get("unavailable_ids"):
            raise ValueError(f"Missing generated IDs for {path}")
        if comparison["mismatches"]:
            raise ValueError(result["comparisons"][0]["mismatches"][:1])
        (path.parent / f"{family}.{direction}.audit.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        score = result["scores"][1]
        print(family, direction, score["success"], score["bleu"], score["chrf"])


if __name__ == "__main__":
    rows = list(collect())
    if len(rows) != 92 or sum(r["count"] for r in rows) != 6200:
        raise ValueError("Missing or unexpected runs")
    with (ROOT / "rounds.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "reports,", sum(r["count"] for r in rows), "requests")
    groups = {}
    for r in rows:
        key = (r["file"].split("/")[0], r["model"], r["direction"], r["clients"], r["method"], r["split"])
        groups.setdefault(key, []).append(r)
    for key, group in groups.items():
        print(*key, len(group), *(round(median(x[field] for x in group), 3)
                                for field in ("rate", "p95", "cpuMs", "peakMiB")))
    quality()
