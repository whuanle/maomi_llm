"""Uninstrumented, two efficiency core attention ablation. Excluded from capacity."""
import json
import os
import subprocess

from run import HERE, LAB, WEIGHTS

folder = HERE / "attention"
folder.mkdir(exist_ok=True)
for i in range(3):
    for version in (["check", "v6"] if i % 2 == 0 else ["v6", "check"]):
        target = folder / f"{version}.{i}.json"
        if not target.exists():
            command = ["dotnet", LAB / version / "bin/Runner/release/Runner.dll", "qingyi", WEIGHTS["qingyi"],
                       HERE / "reference/data/tune.en-zh.jsonl", HERE / "reference/data/warmup.en-zh.jsonl", target,
                       1, 1, 786432, 2, 2]
            subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, DOTNET_TieredCompilation="0"))
        data = json.loads(target.read_bytes())
        current = {r["id"]: r["output"] for r in data["results"]}
        if version == "check":
            original = current
        assert original == current
        print(version, i, data["summary"]["rate"], data["summary"]["p95"], flush=True)
