"""Replay JevOS v4 Q8, v4 Q4 and v5 Q8 against the same question order."""

import argparse
import os
import sys
from pathlib import Path


CPUS = [12, 13, 14, 15]


# Reuse the archived Web driver and its original, immutable community question plan.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--driver", type=Path, default=Path("artifacts/replay4"))
    parser.add_argument("--levels", type=int, nargs="+", default=[8, 32, 1])
    parser.add_argument("--out", type=Path, default=Path("artifacts/round5"))
    parser.add_argument("--reference")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    args.mode = "int8"
    if not __debug__:
        raise RuntimeError("Run without -O to enable correctness checks")
    sys.path.append(str(args.driver.resolve()))
    import round4

    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    round4.common.CPUS = CPUS
    round4.common.MODELS = round4.common.MODELS[:3]
    if not max(args.levels) <= args.limit <= 100:
        parser.error("Need at least one request per client and at most 100 questions")
    args.out.mkdir(parents=True, exist_ok=True)
    round4.run(args, "mixed")


if __name__ == "__main__":
    main()
