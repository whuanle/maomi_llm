"""Run one large publisher checkpoint at a time to bound combined resident memory."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "upstream")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--split", default="business")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", nargs="+", default=["en-zh", "zh-en"])
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    errors = []
    for family in options.models:
        pairs = ["en-zh"] if family == "marian" else options.pairs
        command = [sys.executable, "-B", "-X", "utf8", str(ROOT / "hf_cpu.py"), family,
                   "--pairs", *pairs, "--out", str(options.out), "--split", options.split,
                   "--limit", str(options.limit), "--threads", str(options.threads)]
        log = options.out / f"{family}.{options.split}.{options.limit}.log"
        with log.open("w", encoding="utf8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        print(family, result.returncode, log, flush=True)
        if result.returncode:
            errors.append(family)
    if errors:
        raise RuntimeError("Check logs for: " + ", ".join(errors))
