"""Replay one sentence per tune length group through the original and optimized synchronous APIs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import HERE, LAB, WEIGHTS
from report import write


def run(model, version, sample, warmup, identifiers, *, core=18, folder="single-core"):
    output = HERE / "decoder/results" / folder
    output.mkdir(exist_ok=True)
    target = output / f"{model}.{version}.json"
    if not target.exists():
        runner = LAB / version / "bin/Runner/release/Runner.dll"
        temporary = target.with_suffix(".tmp")
        command = ["dotnet", runner, model, WEIGHTS[model], sample, warmup, temporary,
                   "1", "1", str(1 << core), "2", "1"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1"))
        temporary.replace(target)
    report = json.loads(target.read_bytes())
    summary = report["summary"]
    assert summary["family"] == model and summary["affinity"] == 1 << core
    assert summary["clients"] == summary["workers"] == summary["cores"] == 1
    if "remainingBudget" in summary:
        assert summary["remainingBudget"] == 0
    assert [r["id"] for r in report["results"]] == identifiers
    print(model, version, summary["seconds"], summary["rate"], flush=True)
    return report


def measure(scratch):
    data = HERE / "reference/data"
    pool = list(map(json.loads, (data / "tune.en-zh.jsonl").read_bytes().splitlines()))
    selected = [next(row for row in pool if row["group"] == f"q{i}") for i in range(1, 6)]
    identifiers = [row["id"] for row in selected]
    sample = scratch / "tune5.jsonl"
    sample.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf8")
    warmup = scratch / "warmup.jsonl"
    warmup.write_bytes((data / "warmup.en-zh.jsonl").read_bytes().splitlines()[0] + b"\n")
    for model in ("plamo", "hunyuan", "index"):
        baseline = None
        for version in ("base", "candidate"):
            report = run(model, version, sample, warmup, identifiers)
            summary = report["summary"]
            assert summary["success"] == len(identifiers)
            assert all(r["status"] == "ok" and not r["output"]["limit"] for r in report["results"])
            outputs = [summary["first"]] + [r["output"] for r in report["results"]]
            if baseline is None:
                baseline = outputs
            assert outputs == baseline, (model, version)
            yield dict(model=model, version=version, core=18, ids=" ".join(identifiers),
                       generated=sum(o["generated"] for o in outputs[1:]), seconds=summary["seconds"],
                       rate=summary["rate"], p95=summary["p95"], cpuMsPerSuccess=summary["cpuMs"]/len(identifiers),
                       peak=summary["peak"], budgetPeak=summary["budgetPeak"], loadMs=summary["loadMs"],
                       firstMs=summary["firstMs"])


if __name__ == "__main__":
    psutil.Process().cpu_affinity([18])
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        write("decoder/results/single-core/summary.csv", list(measure(Path(folder))))
