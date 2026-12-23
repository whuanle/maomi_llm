"""Repeat the single-client and 32-client endpoints around the final eight-client run."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from run import HERE, LAB, WEIGHTS, exclusive

ROOT = HERE / "reference"
sys.path.insert(0, str(ROOT))
from score import audit

folder = HERE / "quiet"
folder.mkdir(exist_ok=True)
trials = []
with tempfile.TemporaryDirectory(dir=LAB) as tmp:
    manifest = Path(tmp) / "sample.jsonl"
    for clients in (1, 32):
        workers = min(clients, 4)
        variants = ["base", "pair", "ct2"]
        if clients == 32:
            variants.append("double")
        for cycle in range(3):
            for pair in ("en-zh", "zh-en"):
                source = ROOT / f"data/dev.{pair}.jsonl"
                items = source.read_bytes().splitlines()
                random.Random(20261223 + cycle).shuffle(items)
                manifest.write_bytes(b"\n".join(items) + b"\n")
                reports = {}
                with exclusive():
                    for variant in variants[cycle:] + variants[:cycle]:
                        target = folder / f"qingyi.{pair}.dev100.b2.c{clients}.w{workers}.r{cycle}.{variant}.json"
                        inputs = [WEIGHTS["qingyi"], manifest, ROOT / f"data/warmup.{pair}.jsonl", target.with_suffix(".tmp")]
                        if variant == "ct2":
                            inter, intra = workers, 4 // workers
                            target = folder / f"ct2.dev.{pair}.b2.w{inter}x{intra}.c{clients}.r{cycle}.json"
                            cmd = [sys.executable, "-X", "utf8", "-B", ROOT / "ct2.py", "--model", WEIGHTS["qingyi"].parent,
                                   "--fifo", "--out", folder, "--pairs", pair, "--rounds", cycle, "--cpus", "0,2,4,6",
                                   "--clients", clients, "--inter", inter, "--intra", intra, "--split", "dev"]
                        elif variant == "double":
                            cmd = ["dotnet", LAB / "batch/bin/Batch/release/Batch.dll", *inputs, 85, clients, 2]
                        else:
                            cmd = ["dotnet", LAB / variant / "bin/Runner/release/Runner.dll",
                                   "qingyi", *inputs, clients, workers, 85, 2, 4]
                        if not target.exists():
                            subprocess.run(list(map(str, cmd)), env=dict(os.environ, DOTNET_TieredCompilation="0"),
                                           check=True, stdout=subprocess.DEVNULL)
                            if variant != "ct2":
                                target.with_suffix(".tmp").replace(target)
                        reports[variant] = target
                        meta = json.loads(target.read_bytes())["summary"]
                        assert meta["success"] == 100
                        print(target.name, meta["rate"], meta["p95"], flush=True)
                trials.append((source, [reports[key] for key in variants], cycle))

checks = [audit(source, reports, cycle) for source, reports, cycle in trials]
(folder / "edges.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf8")
for check in checks:
    assert not check["comparisons"][0]["mismatches"]
    if len(check["comparisons"]) == 3:
        assert not check["comparisons"][2]["mismatches"]
