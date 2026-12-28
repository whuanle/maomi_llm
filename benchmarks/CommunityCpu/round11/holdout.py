"""Replay the translation holdout and isolate the large-vocabulary mapping policy."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if os.name == "nt":
    import psutil
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from translation import LAB, REF, WEIGHTS
    ROOT = LAB / "r11/win"
    DATA = REF / "data"
    TRANSLATIONS = {"small100": (WEIGHTS["small100"], "default")}
else:
    from linux import ROOT, TRANSLATIONS
    DATA = ROOT / "translation/data"


def command(version, family, result):
    weights, layout = TRANSLATIONS[family]
    if os.name == "nt":
        runner = ["dotnet", ROOT / version / "bin/Runner.dll"]
    else:
        runner = [ROOT / version / "mt/Runner"]
    return [*runner, family, ROOT / weights, DATA / "devtest.en-zh.jsonl",
            DATA / "warmup.en-zh.jsonl", result, "8", "8", "85", "1", "4", layout]


def replay(version):
    folder = ROOT / ("holdout" if version == "candidate" else f"holdout-{version}")
    folder.mkdir(exist_ok=True)
    for family in TRANSLATIONS:
        if version == "base" and family == "m2m100":
            continue
        if version in ("tuned", "balanced") and family != "small100":
            continue
        result = folder / (family + ".json")
        with result.with_suffix(".log").open("wb") as log:
            subprocess.run(command(version, family, result), stdout=log, check=True)
        print(version, family, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+", choices=["candidate", "base", "tuned", "balanced"])
    args = parser.parse_args()
    if os.name == "nt":
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        os.environ.update(DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for version in args.versions:
        replay(version)
