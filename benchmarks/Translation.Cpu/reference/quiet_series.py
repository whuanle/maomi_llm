"""Rotate selected native builds and CT2 layouts inside one reserved quiet window."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from batch_audit import verify_calls
from batch_ct2 import PAIRS, ROOT, SEED, exclusive, filename
from corpus import digest
from score import audit, compare, index_report
from summarize import manifest, verify_metrics, write

sys.path.insert(0, str(ROOT.parent))
from run import LAB, WEIGHTS


def native(folder, manifest, pair, cycle, build):
    target = folder / f"qingyi.{pair}.dev100.b2.c8.w4.r{cycle}.{build}.json"
    if not target.exists():
        inputs = [WEIGHTS["qingyi"], manifest, ROOT / f"data/warmup.{pair}.jsonl", target.with_suffix(".tmp")]
        if build == "double":
            command = ["dotnet", LAB / "batch/bin/Batch/release/Batch.dll", *inputs, 85, 8, 2]
        else:
            command = ["dotnet", LAB / build / "bin/Runner/release/Runner.dll", "qingyi", *inputs, 8, 4, 85, 2, 4]
        subprocess.run(list(map(str, command)), env=dict(os.environ, DOTNET_TieredCompilation="0"),
                       check=True, stdout=subprocess.DEVNULL)
        target.with_suffix(".tmp").replace(target)
    meta = json.loads(target.read_bytes())["summary"]
    if (meta["clients"], meta["affinity"], meta["beam"], meta["success"]) != (8, 85, 2, 100):
        raise ValueError("Native configuration mismatch in " + target.name)
    if build == "double" and (meta["size"] != 2 or meta["permits"] > 4):
        raise ValueError("Expected two-row batches on at most four CPU cores")
    print(target.name, meta["success"], round(meta["rate"], 3), round(meta["p95"], 1), flush=True)
    return target


def reference(folder, pair, cycle, config):
    target = filename("dev", pair, config, cycle, folder)
    if not target.exists():
        command = [sys.executable, "-X", "utf8", "-B", ROOT / "batch_ct2.py", "--config", *config,
                   "--model", WEIGHTS["qingyi"].parent, "--split", "dev", "--pairs", pair,
                   "--cycle", cycle, "--out", folder]
        subprocess.run(list(map(str, command)), check=True)
    meta = json.loads(target.read_bytes())["summary"]
    if ([meta["batchSize"], meta["workers"], meta["intra"]] != config or
            (meta["clients"], meta["affinity"], meta["beam"], meta["success"]) != (8, 85, 2, 100)):
        raise ValueError("CT2 configuration mismatch in " + target.name)
    corpus = ROOT / f"data/dev.{pair}.jsonl"
    if meta["inputSha256"] != digest(corpus):
        raise ValueError("CT2 input changed in " + target.name)
    rows = index_report(target, manifest(corpus), cycle)
    verify_calls(target, meta, rows)
    verify_metrics(meta, list(rows.values()))
    return target


def run(folder, builds):
    best = json.loads((ROOT / "batched/selection.json").read_bytes())["bestBatch"]["config"]
    configs = {"single": [1, 4, 1], "batch": best}
    folder.mkdir(exist_ok=True, parents=True)
    reports = []
    with tempfile.TemporaryDirectory(dir=LAB) as temp, exclusive(LAB / "formal.lock"):
        sample = Path(temp) / "sample.jsonl"
        for cycle in range(3):
            offset = cycle % len(builds)
            order = builds[offset:] + builds[:offset]
            for pair in PAIRS:
                corpus = ROOT / "data" / f"dev.{pair}.jsonl"
                rows = corpus.read_bytes().splitlines()
                random.Random(SEED + cycle).shuffle(rows)
                sample.write_bytes(b"\n".join(rows) + b"\n")
                outputs = {}
                for label in order:
                    if label in configs:
                        outputs[label] = reference(folder, pair, cycle, configs[label])
                    else:
                        outputs[label] = native(folder, sample, pair, cycle, label)
                reports.append((cycle, pair, order, corpus, outputs))
    results = []
    for cycle, pair, order, corpus, outputs in reports:
        assessment = audit(corpus, [outputs[key] for key in builds], cycle)
        assessment.update(round=cycle, pair=pair, order=order, builds=builds)
        samples = manifest(corpus)
        indexed = {key: index_report(path, samples, cycle) for key, path in outputs.items()}
        for left, right, name in [("single", "batch", "singleVsBatch"), ("pair", "batch", "pairVsBatch"),
                                  ("double", "batch", "doubleVsBatch"), ("pair", "double", "pairVsDouble"),
                                  ("release", "pair", "releaseVsPair"), ("release", "double", "releaseVsDouble"),
                                  ("base", "release", "baseVsRelease"), ("base", "pair", "baseVsPair"),
                                  ("base", "double", "baseVsDouble")]:
            if left in outputs and right in outputs:
                if left == builds[0]:
                    comparison = assessment["comparisons"][builds.index(right) - 1]
                else:
                    comparison = dict(report=outputs[right].name, **compare(indexed[left], indexed[right], samples))
                assessment[name] = comparison
        results.append(assessment)
    write(folder / "audit.json", results)
    for name in ("baseVsRelease", "baseVsPair", "baseVsDouble", "releaseVsPair", "pairVsDouble", "releaseVsDouble"):
        if any(item.get(name, {}).get("mismatches") for item in results):
            raise ValueError("Native output changed in " + name + ". Inspect audit.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT.parent / "quiet")
    parser.add_argument("--builds", nargs="+", choices=["base", "release", "pair", "double", "single", "batch"],
                        default=["release", "pair", "batch"])
    args = parser.parse_args()
    if len(set(args.builds)) != len(args.builds) or len(args.builds) < 2:
        parser.error("Select at least two distinct builds")
    run(args.out.resolve(), args.builds)
