"""Hard CPU partitions versus a single shared model at fixed process affinity."""
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import psutil
from run import HERE, LAB, WEIGHTS, exclusive


def build(name, root):
    subprocess.run(["dotnet", "build", HERE / "Runner", "-c", "Release", "-m:2", "-v:q",
                    "-p:NuGetAudit=false", f"-p:SourceRootDir={root}/src",
                    "--artifacts-path", LAB / name], check=True)


def measure(build_name, layout, workers, index, manifest):
    name = f"qingyi.en-zh.dev100.b2.c8.w{workers}.r{index}.{layout}-{build_name}.json"
    target = HERE / "replicas" / name
    if target.exists():
        return
    args = ["dotnet", LAB / build_name / "bin/Runner/release/Runner.dll", "qingyi",
            WEIGHTS["qingyi"], manifest, HERE / "reference/data/warmup.en-zh.jsonl",
            target.with_suffix(".tmp"), 8, workers, 85, 2, 4, layout]
    subprocess.run(list(map(str, args)), check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, DOTNET_TieredCompilation="0"))
    raw = json.loads(target.with_suffix(".tmp").read_bytes())
    summary = raw["summary"]
    assert summary["remainingBudget"] == 0 and summary["success"] == 100, summary
    assert sum(summary["permitPeaks"]) <= 4, summary
    target.with_suffix(".tmp").replace(target)
    print(name, summary["rate"], summary["peak"], summary["permitPeaks"], flush=True)


if __name__ == "__main__":
    original = Path(os.environ.get("MT_BASE", "G:/maomi-translation-base"))
    proc = psutil.Process()
    cpus = proc.cpu_affinity()
    proc.cpu_affinity(cpus[-2:])
    build("before", original)
    build("after", HERE.parents[1])
    proc.cpu_affinity(cpus)
    (HERE / "replicas").mkdir(exist_ok=True)
    runs = [("before", "replicas", 4), ("after", "replicas", 1), ("after", "replicas", 2),
            ("after", "replicas", 4), ("after", "shared", 4)]
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        manifest = Path(directory) / "inputs.jsonl"
        for index in range(3):
            samples = (HERE / "reference/data/dev.en-zh.jsonl").read_bytes().splitlines()
            random.Random(20261223 + index).shuffle(samples)
            manifest.write_bytes(b"\n".join(samples) + b"\n")
            with exclusive():
                for config in runs if index % 2 == 0 else runs[::-1]:
                    measure(*config, index, manifest)
