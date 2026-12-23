"""Collect per-stage thread costs on Windows. These binaries never enter throughput tables."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import psutil

from run import HERE, LAB, WEIGHTS
from report import write


def collect(source, core):
    psutil.Process().cpu_affinity([core])
    output = HERE / "resources"
    output.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=LAB) as scratch:
        for label, tree in [("base", source), ("pair", HERE.parents[1])]:
            folder = Path(scratch) / label
            subprocess.run([sys.executable, HERE / "profile.py", tree, folder, "--resources"], check=True)
            binary = folder / "build/bin/Profile/release/Profile.dll"
            for pair in ("en-zh", "zh-en"):
                manifest = HERE / f"reference/data/dev.{pair}.jsonl"
                data = subprocess.check_output(["dotnet", binary, WEIGHTS["qingyi"], manifest, str(1 << core)],
                                               env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1"))
                baseline = HERE / f"trace/{pair}.r0.base.jsonl"
                gold = {r["id"]: r for r in map(json.loads, baseline.read_bytes().splitlines())}
                measurements = list(map(json.loads, data.splitlines()))
                assert len(gold) == len(measurements) == 100 and {r["id"] for r in measurements} == gold.keys()
                for item in measurements:
                    assert all(item[k] == gold[item["id"]][k] for k in ("Source", "Ids", "result"))
                for stage in measurements[0]["Measures"]:
                    totals = [r["Measures"][stage] for r in measurements]
                    scan = stage == "project"
                    rows.append(dict(build=label, pair=pair, cpu=core, sentences=len(totals), stage=stage,
                                     calls=sum(t["Calls"] for t in totals),
                                     wallMs=sum(t["Wall"] for t in totals) * 1000 / measurements[0]["frequency"],
                                     threadMs=sum(t["Cpu"] for t in totals) / 10000,
                                     cycles=sum(t["Cycles"] for t in totals), allocated=sum(t["Allocated"] for t in totals),
                                     weightReads=sum(r["WeightReads"] for r in measurements) if scan else None,
                                     outputWrites=sum(r["OutputWrites"] for r in measurements) if scan else None))
                (output / f"{pair}.{label}.jsonl").write_bytes(data)
                print(label, pair, len(measurements), flush=True)
    write("resources/totals.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--core", type=int, default=16)
    args = parser.parse_args()
    collect(args.base, args.core)
