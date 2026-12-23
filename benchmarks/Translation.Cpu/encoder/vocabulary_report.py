"""Replay F32 source IDs, validate all output rows, and summarize fixed-core vocabulary runs."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "reference"
sys.path[:0] = [str(ROOT), str(REFERENCE)]
from corpus import digest
from report import summarize
from score import compare, index_report


def manifest(split):
    path = REFERENCE / f"data/{split}.en-zh.jsonl"
    return {row["id"]: row for row in map(json.loads, path.read_bytes().splitlines())}


def with_ids(path, inputs, cycle, ids):
    rows = index_report(path, inputs, cycle)
    for key, row in rows.items():
        output = row["output"]
        if row["status"] != "ok" or output["inputTokens"] != len(ids[key]) or output["generated"] != len(output["ids"]):
            raise ValueError(f"{path.name} failed or has the wrong token count for {key}")
        output.setdefault("sourceIds", ids[key])
    return rows


def verify(path, inputs, cycle, ids, original):
    actual = with_ids(path, inputs, cycle, ids)
    result = compare(original, actual, inputs)
    if result["differences"] or result["matchingRows"] != len(inputs):
        raise ValueError(f"{path.name}: {result['mismatches'][:1]}")
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=digest(path), matchingRows=len(inputs))


def audit(work):
    before, after = [work / f"source-{version}/marian-f32.json" for version in ("base", "batched")]
    ids = json.loads(after.read_bytes())
    if len(ids) != 1132 or before.read_bytes() != after.read_bytes():
        raise ValueError("Source tokenizer mismatch")
    result = dict(sourceReplayPlatform="Windows", sourceSha256=[digest(before), digest(after)],
                  sequences=len(ids), quality=[], runs={})
    for split in ("business", "devtest"):
        inputs = manifest(split)
        original = with_ids(HERE / f"quality/marian-f32.en-zh.{split}.base.json", inputs, 0, ids)
        path = HERE / f"quality/marian-f32.en-zh.{split}.batched.json"
        result["quality"].append(verify(path, inputs, 0, ids, original))
    inputs = manifest("dev")
    anchor = ROOT / "light-final/marian-f32.en-zh.dev100.b2.c8.w4.r0.base.json"
    original = with_ids(anchor, inputs, 0, ids)
    for host, base, mask in (("Windows", ROOT, 85), ("Linux", ROOT / "linux", 15)):
        directory = base / "marian-batched"
        reports = {}
        for clients, workers in ((1, 1), (8, 8), (32, 8)):
            prefix = f"marian-f32.en-zh.dev100.b2.c{clients}.w{workers}"
            versions = ("base", "marian-batch") if clients == 8 else ("marian-batch",)
            for version in versions:
                rounds = []
                for cycle in range(3 if clients == 8 else 1):
                    path = directory / f"{prefix}.r{cycle}.{version}.json"
                    checked = verify(path, inputs, cycle, ids, original)
                    meta = json.loads(path.read_bytes())["summary"]
                    if (meta["clients"], meta["workers"], meta["affinity"], meta["cores"]) != (clients, workers, mask, 4):
                        raise ValueError(f"Incorrect CPU or client settings for {path}")
                    peaks = meta.get("permitPeaks", [])
                    if not meta["avx2"] or not meta["fma"] or meta.get("remainingBudget", 0) or any(n > 4 for n in peaks):
                        raise ValueError(f"Unexpected kernels, resource peak or leak for {path}")
                    if version == "marian-batch" and (not peaks or "remainingBudget" not in meta):
                        raise ValueError(f"Missing resource counters for {path}")
                    rounds.append({**checked, **summarize(path), "assembly": meta["assembly"],
                                   "permitPeaks": peaks, "remainingBudget": meta.get("remainingBudget")})
                stats = {k: median(row[k] for row in rounds)
                         for k, v in rounds[0].items() if isinstance(v, (int, float))}
                reports[f"{version}-c{clients}"] = dict(median=stats, rounds=rounds)
                print(host, version, clients, [round(row["rate"], 3) for row in rounds],
                      [round(stats[k], 3) for k in ("rate", "p95", "cpuMsPerSuccess", "cores", "perSecondWithin2s")])
        source = REFERENCE if host == "Windows" else base
        reference = []
        for cycle in range(3):
            path = source / "converted-batched/dev" / f"marian.float32.dev.en-zh.100.batch8.w1x4.c8.r{cycle}.json"
            reference.append({**verify(path, inputs, cycle, ids, original), **summarize(path)})
        reports["ct2BatchRate"] = median(r["rate"] for r in reference)
        reports["relativeToCT2"] = reports["marian-batch-c8"]["median"]["rate"] / reports["ct2BatchRate"]
        result["runs"][host] = reports
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    report = audit(parser.parse_args().work)
    (HERE / "quality/vocabulary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
