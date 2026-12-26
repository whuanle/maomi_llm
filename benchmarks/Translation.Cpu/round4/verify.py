"""Recompute the fourth series from raw reports, including the original limit stops."""
import argparse
import csv
import json
import math
from statistics import median
import sys

from series import ROOT, BENCH, DATA, MODELS, baseline
from documents import verify as verify_documents

sys.path.insert(0, str(BENCH / "reference"))
from score import audit, index_report, compare


def check(paths, split, cycle, clients, workers, root=ROOT, series=None, ct_config=(8, 1, 4)):
    manifest = {r["id"]: r for r in map(json.loads, (DATA / f"{split}.en-zh.jsonl").read_bytes().splitlines())}
    builds = json.loads((root / "builds.json").read_bytes())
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
                    "4.9.3", "cpu", "float32", *ct_config]:
                raise ValueError(path)
        else:
            version = path.stem.split(".")[-1]
            if version in builds:
                family = "Marian" if stats["family"] == "marian" else "M2M100"
                if (stats["assembly"] != builds[version][f"Maomi.LLM.Runtime.Translation.{family}.dll"]
                        or stats["runner"] != builds[version]["Runner.dll"]):
                    raise ValueError(f"Binary mismatch for {path}")
            if (stats["adapter"] != "BatchedAdapter" or stats["workers"] != workers or
                    stats["remainingBudget"] or max(stats["permitPeaks"]) > 4):
                raise ValueError(path)
        times = sorted(row["ms"] for row in indexed.values())
        for percentile in (50, 95, 99):
            if abs(times[math.ceil(len(times) * percentile / 100) - 1] - stats[f"p{percentile}"]) > 1e-6:
                raise ValueError((path, percentile))
        if not math.isclose(stats["rate"], len(times) / stats["seconds"]):
            raise ValueError(path)
        queue = sorted(row["queueMs"] for row in indexed.values())
        service = sorted(row["ms"] - row["queueMs"] for row in indexed.values())
        rank = math.ceil(len(times) * .95) - 1
        within_two_seconds = sum(t <= 2000 for t in times)
        yield dict(within2s=within_two_seconds, rate2s=within_two_seconds / stats["seconds"],
                   series=series or (path.relative_to(root).parts[0] if version != "ct2" else "native"),
                   queueP95=queue[rank], serviceP95=service[rank], file=path.relative_to(root).as_posix(),
                   model=stats["family"], version=version,
                   split=split, cycle=cycle, clients=clients, workers=stats["workers"],
                   matched=changes["matchingRows"], success=stats["success"],
                   **{k: stats[k] for k in ("rate", "seconds", "p50", "p95", "p99", "busyCores",
                                            "charsPerSecond", "tokensPerSecond", "loadMs", "firstMs")},
                   cpuMsPerSentence=stats["cpuMs"] / len(times), peakMiB=stats["peak"] / 2**20,
                   allocatedBytes=stats.get("allocatedBytes", ""), budgetPeak=stats.get("budgetPeak", ""),
                   assembly=stats["assembly"])


def timing():
    def tune(folder, clients, workers, variants, rounds):
        for cycle in range(rounds):
            name = f"{model}.en-zh.tune40.b1.c{clients}.w{workers}.r{cycle}"
            paths = [ROOT / folder / f"{name}.{v}.json" for v in variants]
            yield from check(paths, "tune", cycle, clients, workers)

    builds = ["r3final", "r4final"]
    for model in MODELS:
        for cycle in range(3):
            native = [ROOT / "native" / f"{model}.en-zh.dev100.b1.c8.w8.r{cycle}.{v}.json" for v in builds]
            family = model.split("-")[0]
            reference = ROOT / "ct2/dev" / f"{family}.float32.dev.en-zh.100.batch8.w1x4.c8.r{cycle}.json"
            yield from check([*native, reference], "dev", cycle, 8, 8)
        if model == "marian-f32":
            yield from tune("pilot", 8, 8, ["r3final", "r4group", "r4tile1", "r4idle"], 2)
            yield from tune("stride", 1, 1, ["r3final", "r4gate", "r4final"], 2)
        for workers in (4, 8):
            yield from tune("gates", 8, workers, ["r3final", "r4idle", "r4gate"], 1)
        for clients, workers, rounds in [(1, 1, 1), (8, 4, 3), (32, 8, 1)]:
            yield from tune("scale", clients, workers, builds, rounds)


def lengths(reports, root=ROOT, series="native"):
    rows = []
    for run in reports:
        if run["series"] != series:
            continue
        results = json.loads((root / run["file"]).read_bytes())["results"]
        for group in ("q1", "q2", "q3", "q4", "q5"):
            subset = [r for r in results if r["group"] == group]
            if len(subset) != 20:
                raise ValueError((run["file"], group))
            sources = [r["output"]["sourceTokens"] for r in subset]
            times = sorted(r["ms"] for r in subset)
            rows.append(dict(model=run["model"], version=run["version"], cycle=run["cycle"], group=group,
                             minSource=min(sources), maxSource=max(sources), count=len(subset),
                             generated=sum(r["output"]["generated"] for r in subset),
                             p50=times[9], p95=times[18], file=run["file"]))
    return rows


def diagnostics():
    hidden = json.loads((ROOT / "hidden.json").read_bytes())["marian"]
    base, current = hidden["r3final"], hidden["r4final"]
    sample = ROOT / "pilot/marian-f32.en-zh.tune40.b1.c8.w8.r0.r3final.json"
    outputs = json.loads(sample.read_bytes())["results"]
    count = sum(row["output"]["generated"] for row in outputs)
    groups = current["groups"]
    if (base["sha256"] != current["sha256"] or set(current["sha256"]) != {row["id"] for row in outputs}
            or base["groups"] != {"1": count} or base["steps"] != count or current["steps"] != count
            or not 2 <= max(map(int, groups)) <= 3 or sum(int(size) * n for size, n in groups.items()) != count):
        raise ValueError("Invalid decoder diagnostics for Marian")
    print("Marian", count, "equivalent steps", groups)


def quality():
    for model in MODELS:
        for pair in (["en-zh"] if model == "marian-f32" else ["en-zh", "zh-en"]):
            path = ROOT / "quality" / f"{model}.{pair}.devtest.r4final.json"
            meta = json.loads(path.read_bytes())["summary"]
            timed = ROOT / "native" / f"{model}.en-zh.dev100.b1.c8.w8.r0.r4final.json"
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
    verify_documents()
    rows = list(timing())
    for filename, records in [("rounds.csv", rows), ("lengths.csv", lengths(rows))]:
        with (ROOT / filename).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(len(rows), "reports", sum(r["success"] for r in rows), "translations")
    groups = {}
    for row in rows:
        key = (row["series"], row["model"], row["clients"], row["workers"], row["version"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        print(*key, *(round(median(x[k] for x in group), 3)
                      for k in ("rate", "p95", "cpuMsPerSentence", "peakMiB")))
    if not args.timing_only:
        quality()
