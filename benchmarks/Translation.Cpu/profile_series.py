"""Alternate the original and final single-core stage probes on the same CPU."""
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import psutil
from run import HERE, LAB, WEIGHTS, exclusive

with tempfile.TemporaryDirectory(dir=LAB) as temp:
    manifest = Path(temp) / "trace.jsonl"
    for cycle in range(3):
        for pair in ("en-zh", "zh-en"):
            records = (HERE / f"reference/data/dev.{pair}.jsonl").read_bytes().splitlines()
            random.Random(20261223 + cycle).shuffle(records)
            manifest.write_bytes(b"\n".join(records) + b"\n")
            gold = None
            with exclusive():
                psutil.Process().cpu_affinity([0])
                for build in (("base", "pair") if cycle % 2 == 0 else ("pair", "base")):
                    dll = LAB / f"prof-{build}/build/bin/Profile/release/Profile.dll"
                    out = HERE / f"trace/{pair}.r{cycle}.{build}.jsonl"
                    if not out.exists():
                        data = subprocess.check_output(["dotnet", dll, WEIGHTS["qingyi"], manifest, "1"],
                            env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1"))
                        out.write_bytes(data)
                    items = [json.loads(r) for r in out.read_bytes().splitlines()]
                    current = [(r["id"], r["Source"], r["Ids"], r["result"]) for r in items]
                    assert len(current) == 100
                    if gold is None:
                        gold = current
                    assert gold == current, out
                    print(out.name, sum(r["ms"]["total"] for r in items), flush=True)
