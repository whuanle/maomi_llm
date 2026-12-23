"""Check whether borrowing idle cores for smaller matrices also helps on the 100-sentence dev split."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

if os.name == "nt":
    from run import HERE, LAB, WEIGHTS, exclusive
    from threshold import build, DATA
else:
    from ct2 import exclusive as linux_lock

    LAB = Path(__file__).resolve().parent
    HERE = LAB / "out"
    DATA = LAB / "data"
    WEIGHTS = {"qingyi": LAB / "qingyi/model.bin"}

    def exclusive():
        return linux_lock(LAB / "formal.lock")

    def build(level):
        return LAB / ("release" if level == 8 else "threshold-1") / "Runner"


def measure(explicit_budget):
    output = HERE / ("threshold-confirmed" if explicit_budget else "threshold")
    if os.name == "nt":
        binaries = {level: ["dotnet", build(level)] for level in (8, 1)}
        mask = 85
    else:
        os.sched_setaffinity(0, {0, 1, 2, 3})
        binaries = {level: [build(level)] for level in (8, 1)}
        mask = 15
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        manifest = Path(folder) / "dev.jsonl"
        for cycle in range(3):
            for pair in ("en-zh", "zh-en"):
                source = (DATA / f"dev.{pair}.jsonl").read_bytes().splitlines()
                random.Random(20261223 + cycle).shuffle(source)
                manifest.write_bytes(b"\n".join(source) + b"\n")
                for clients in (1, 8):
                    workers = min(4, clients)
                    gold = None
                    with exclusive():
                        for level in ((8, 1) if cycle % 2 == 0 else (1, 8)):
                            target = output / f"qingyi.{pair}.dev100.b2.c{clients}.w{workers}.r{cycle}.mac{level}.json"
                            if not target.exists():
                                cmd = [*binaries[level], "qingyi", WEIGHTS["qingyi"], manifest,
                                       DATA / f"warmup.{pair}.jsonl", target.with_suffix(".tmp"), clients, workers, mask, 2, 4]
                                if explicit_budget:
                                    cmd.append("shared")
                                subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL,
                                               env=dict(os.environ, DOTNET_TieredCompilation="0"))
                                target.with_suffix(".tmp").replace(target)
                            raw = json.loads(target.read_bytes())
                            rows = [(r["id"], r["status"], r["output"]) for r in raw["results"]]
                            if gold is None:
                                gold = rows
                            stats = raw["summary"]
                            assert gold == rows and stats["success"] == 100
                            if explicit_budget:
                                assert stats["remainingBudget"] == 0 and stats["permitPeaks"][0] <= 4
                                if clients == 8:
                                    assert stats["permitPeaks"] == [4]
                            print(target.name, stats["rate"], stats["p95"], stats["cpuMs"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explicit-budget", action="store_true", help="Require a measured four-permit MemoryBudget.")
    measure(parser.parse_args().explicit_budget)
