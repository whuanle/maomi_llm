"""Alternate real packed matrices on a fixed physical CPU outside the service timing runs."""
import argparse
import json
from pathlib import Path
import os
import shutil
from statistics import median
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from run import LAB, WEIGHTS, exclusive


def measure(version, cycle, folder):
    dest = ROOT / "matrices" / f"{version}.{cycle}.json"
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        for name in ["Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.M2M100.dll"]:
            shutil.copyfile(LAB / version / "bin/Runner/release" / name, folder / name)
        env = dict(os.environ, DOTNET_TieredCompilation="0")
        if cycle == 0:
            env.update(DOTNET_JitDisasm="*CompactDecoderProjection:ProjectThree*",
                       DOTNET_JitStdOutFile=str(LAB / f"{version}.disasm"))
        with exclusive():
            subprocess.run(["dotnet", folder / "Maomi.LLM.M2M100.Tests.dll", WEIGHTS["small100"], dest],
                           check=True, env=env)
    rows = json.loads(dest.read_bytes())
    print(version, cycle, [round(median(r["times"]), 3) for r in rows], flush=True)
    return [(r["tensor"], r["rows"], r["sha256"]) for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    base = None
    with tempfile.TemporaryDirectory(dir=LAB) as temp:
        folder = Path(temp)
        shutil.copytree(LAB / "r5micro/bin/Projection/release", folder, dirs_exist_ok=True)
        for i in range(args.rounds):
            for variant in args.versions[::1 if i % 2 == 0 else -1]:
                record = measure(variant, i, folder)
                if base is not None and base != record:
                    raise ValueError((variant, i, "matrix result mismatch"))
                base = record
