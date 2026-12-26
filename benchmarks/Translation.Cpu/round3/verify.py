"""Recompute the third series from raw reports, including the original limit stops."""
import argparse
import csv
import json
import math
from statistics import median
import sys

from series import ROOT, BENCH, DATA, MODELS, baseline

sys.path.insert(0, str(BENCH / "reference"))
from score import audit, index_report, compare


def check(paths, split, cycle, clients, workers):
    manifest = {r["id"]: r for r in map(json.loads, (DATA / f"{split}.en-zh.jsonl").read_bytes().splitlines())}
    before = None
    for path in paths:
        indexed = index_report(path, manifest, cycle)
        if before is None:
            before = indexed
        changes = compare(before, indexed, manifest)
        if changes["mismatches"] or changes["differences"].get("unavailable_ids"):
            raise ValueError((path, changes["mismatches"][:1]))
        stats = json.loads(path.read_bytes())["summary"]
        if [stats[k] for k in ("affinity", "cores", "beam", "clients", "success")] != [85, 4, 1, clients, len(manifest)]:
            raise ValueError(path)
        if "engine" in stats:
            version = "ct2"
            if [stats[k] for k in ("ct2", "device", "computeType", "batchSize", "workers", "intra")] != [
                    "4.9.3", "cpu", "float32", 8, 1, 4]:
                raise ValueError(path)
        else:
            version = path.stem.split(".")[-1]
            if (stats["adapter"] != "BatchedAdapter" or stats["workers"] != workers or
                    stats["remainingBudget"] or max(stats["permitPeaks"]) > 4):
                raise ValueError(path)
        times = sorted(row["ms"] for row in indexed.values())
        for percentile in (50, 95, 99):
            if abs(times[math.ceil(len(times) * percentile / 100) - 1] - stats[f"p{percentile}"]) > 1e-6:
                raise ValueError((path, percentile))
        if not math.isclose(stats["rate"], len(times) / stats["seconds"]):
            raise ValueError(path)
        yield dict(file=path.relative_to(ROOT).as_posix(), model=stats["family"], version=version,
                   split=split, cycle=cycle, clients=clients, workers=stats["workers"],
                   matched=changes["matchingRows"], success=stats["success"],
                   **{k: stats[k] for k in ("rate", "seconds", "p50", "p95", "p99", "busyCores",
                                            "charsPerSecond", "tokensPerSecond", "loadMs", "firstMs")},
                   cpuMsPerSentence=stats["cpuMs"] / len(times), peakMiB=stats["peak"] / 2**20,
                   allocatedBytes=stats.get("allocatedBytes", ""), budgetPeak=stats.get("budgetPeak", ""),
                   assembly=stats["assembly"])


def timing():
    for model in MODELS:
        for cycle in range(3):
            native = [ROOT / "native" / f"{model}.en-zh.dev100.b1.c8.w8.r{cycle}.{v}.json"
                      for v in ("r3base", "r3final")]
            reference = ROOT / "ct2/dev" / f"{model.split('-')[0]}.float32.dev.en-zh.100.batch8.w1x4.c8.r{cycle}.json"
            yield from check([*native, reference], "dev", cycle, 8, 8)
        variants = ["r3base", "r3top", "r3enc", "r3final"]
        if model != "marian-f32":
            variants += ["r3ff", "r3pair", "r3three"]
        paths = [ROOT / "pilot" / f"{model}.en-zh.tune40.b1.c8.w8.r0.{v}.json" for v in variants]
        yield from check(paths, "tune", 0, 8, 8)
        for clients, workers in [(1, 1), (8, 4), (32, 8)]:
            paths = [ROOT / "scale" / f"{model}.en-zh.tune40.b1.c{clients}.w{workers}.r0.{v}.json"
                     for v in ("r3base", "r3final")]
            yield from check(paths, "tune", 0, clients, workers)


def diagnostics():
    profiles = json.loads((ROOT / "backend.json").read_bytes())
    hidden = json.loads((ROOT / "hidden.json").read_bytes())
    for model in MODELS:
        family = model.split("-")[0]
        trace = profiles[family]
        if (trace["version"] != "4.9.3" or not trace["calls"] or
                any(not key.endswith("threads=4") for key in trace["calls"])):
            raise ValueError(f"Unexpected CT2 trace for {model}")
        if family == "marian":
            continue
        base, current = (hidden[family][version] for version in ("r3base", "r3final"))
        sample = ROOT / "pilot" / f"{family}.en-zh.tune40.b1.c8.w8.r0.r3final.json"
        outputs = json.loads(sample.read_bytes())["results"]
        count = sum(row["output"]["generated"] for row in outputs)
        if (base["sha256"] != current["sha256"] or set(current["sha256"]) != {row["id"] for row in outputs}
                or base["groups"] != {"1": count} or base["steps"] != count or current["steps"] != count
                or sum(int(size) * n for size, n in current["groups"].items()) != count):
            raise ValueError(f"Invalid decoder diagnostics for {family}")
        print(family, count, "equivalent steps", current["groups"])


def quality():
    for model in MODELS:
        for pair in (["en-zh"] if model == "marian-f32" else ["en-zh", "zh-en"]):
            path = ROOT / "quality" / f"{model}.{pair}.devtest.r3final.json"
            meta = json.loads(path.read_bytes())["summary"]
            timed = ROOT / "native" / f"{model}.en-zh.dev100.b1.c8.w8.r0.r3final.json"
            identity = json.loads(timed.read_bytes())["summary"]
            if (meta["count"] != 1012 or meta["remainingBudget"] or
                    any(meta[k] != identity[k] for k in ("runner", "assembly", "workers", "adapter"))):
                raise ValueError(path)
            scores = audit(DATA / f"devtest.{pair}.jsonl", [baseline(model, pair), path], 0)
            changed = scores["comparisons"][0]
            if changed["mismatches"] or changed["differences"].get("unavailable_ids"):
                raise ValueError((path, changed["mismatches"][:1]))
            (path.parent / f"{model}.{pair}.audit.json").write_text(
                json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            score = scores["scores"][1]
            print(model, pair, score["success"], score["bleu"], score["chrf"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    diagnostics()
    rows = list(timing())
    with (ROOT / "rounds.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "reports", sum(r["success"] for r in rows), "translations")
    groups = {}
    for row in rows:
        key = (row["split"], row["model"], row["clients"], row["workers"], row["version"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        print(*key, *(round(median(x[k] for x in group), 3)
                      for k in ("rate", "p95", "cpuMsPerSentence", "peakMiB")))
    if not args.timing_only:
        quality()
