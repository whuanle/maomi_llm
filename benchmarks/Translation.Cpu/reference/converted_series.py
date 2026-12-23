"""Serialize converted-engine diagnostics and CPU measurements to cap memory usage."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--rounds", type=int, nargs="+", default=[0])
    parser.add_argument("--split", default="business")
    parser.add_argument("--out", type=Path, default=ROOT / "converted")
    parser.add_argument("--lock", type=Path, default=Path("G:/mt-lab/formal.lock"))
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--pairs", nargs="+", default=["en-zh", "zh-en"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for cycle in args.rounds:
        for family in args.models:
            command = [sys.executable, "-X", "utf8", "-B", str(ROOT / "converted_cpu.py"), family,
                       "--rounds", str(cycle), "--split", args.split, "--warm", str(args.warm),
                       "--out", str(args.out), "--pairs", *args.pairs]
            if args.limit:
                command += ["--limit", str(args.limit)]
            if args.formal:
                command += ["--lock", str(args.lock), "--cpus", "0,2,4,6"]
            subprocess.run(command, check=True)
