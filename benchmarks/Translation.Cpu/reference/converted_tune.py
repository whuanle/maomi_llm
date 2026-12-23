"""Select a CT2 F32 worker layout on the disjoint en-zh tuning set before the paired runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from corpus import ROOT, digest
from ct2 import exclusive
from score import compare, index_report
from summarize import manifest, verify_metrics, write

FAMILIES = ["marian", "small100", "m2m100"]
LAYOUTS = [(1, 4), (2, 2), (4, 1)]


def measure(folder, model, inter, intra):
    path = folder / f"{model}.float32.tune.en-zh.40.w{inter}x{intra}.c8.r0.json"
    if not path.exists():
        command = [sys.executable, "-X", "utf8", "-B", str(ROOT / "converted_cpu.py"), model,
                   "--inter", str(inter), "--intra", str(intra), "--clients", "8", "--split", "tune",
                   "--pairs", "en-zh", "--cpus", "0,2,4,6", "--out", str(folder)]
        subprocess.run(command, check=True)
    return path


def select(paths):
    corpus = ROOT / "data/tune.en-zh.jsonl"
    samples = manifest(corpus)
    canonical = None
    trials = []
    for path in paths:
        meta = json.loads(path.read_bytes())["summary"]
        if (meta["affinity"], meta["clients"], meta["fifo"], meta["computeType"]) != (85, 8, True, "float32"):
            raise ValueError("Unexpected configuration " + path.name)
        if meta["inputSha256"] != digest(corpus) or meta["success"] != len(samples):
            raise ValueError("Incomplete tuning result " + path.name)
        rows = index_report(path, samples, 0)
        verify_metrics(meta, list(rows.values()))
        if canonical is None:
            canonical = rows
        delta = compare(canonical, rows, samples)
        trials.append(dict(path=path.name, sha256=digest(path), layout=[meta["workers"], meta["intra"]],
                           rate=meta["rate"], p95=meta["p95"], cpuMsPerRequest=meta["cpuMs"]/len(samples),
                           peak=meta["peak"], success=meta["success"], differences=delta["differences"]))
    winner = min(trials, key=lambda run: (-run["rate"], run["p95"], run["cpuMsPerRequest"]))
    return winner["layout"], trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, default=Path("G:/mt-lab/formal.lock"))
    args = parser.parse_args()
    folder = ROOT / "formal/converted-tune"
    choices = {}
    evidence = {}
    for index, model in enumerate(FAMILIES):
        order = LAYOUTS[index:] + LAYOUTS[:index]
        with exclusive(args.lock):
            paths = [measure(folder, model, inter, intra) for inter, intra in order]
        choices[model], evidence[model] = select(paths)
        print(model, choices[model], flush=True)
        time.sleep(.5)
    write(ROOT / "audit/converted-tuning.json", evidence)
    write(ROOT / "formal/converted-choices.json", choices)
