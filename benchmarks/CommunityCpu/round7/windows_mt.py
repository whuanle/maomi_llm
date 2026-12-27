"""Use rebuilt FilteredAdapter drivers and the frozen round-11 rotation."""
import argparse
from pathlib import Path
import sys

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Translation.Cpu/round11"))
from compare import FAMILIES, measure


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    args = parser.parse_args()
    args.old = args.root.resolve() / "base"
    args.out = args.root.resolve() / "candidate"
    for folder in (args.old, args.out):
        if not (folder / "bin/Runner.dll").is_file():
            parser.error(f"Missing translation driver in {folder}/bin")
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    for turn in range(3):
        for family in FAMILIES:
            measure(args, family, turn)
    for turn in range(3):
        measure(args, "m2m100", turn, reverse=True, destination=args.root.resolve() / "mt-reverse")
