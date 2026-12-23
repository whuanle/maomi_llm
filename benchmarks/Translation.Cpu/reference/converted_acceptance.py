"""Run the converted F32 models on the two complete quality sets."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import psutil

from batch_ct2 import run_batches
from converted_batch import ConvertedQueue, FAMILIES
from converted_cpu import Converted, WEIGHTS
from corpus import ROOT
from ct2 import exclusive

OUTPUT = ROOT / "converted-acceptance"
PROCESSORS = {"marian": [16, 17], "small100": [16, 17], "m2m100": [8, 10]}


def filename(family, split, pair="en-zh"):
    count = 1012 if split == "devtest" else 100
    return OUTPUT / f"{family}.float32.{split}.{pair}.{count}.batch8.w1x2.c8.r0.json"


def measure(args):
    proc = psutil.Process()
    cpus = PROCESSORS[args.model]
    proc.cpu_affinity(cpus)
    if proc.cpu_affinity() != cpus:
        raise RuntimeError("Unexpected CPU affinity")
    if all(filename(args.model, split, args.direction).exists() for split in ("devtest", "dev")):
        return
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    engine = Converted(args)
    engine.meta.update(affinity=sum(1 << cpu for cpu in cpus), cores=2)
    splits = ("dev", "devtest") if args.direction == "zh-en" else ("devtest", "dev")
    for split in splits:
        path = filename(args.model, split, args.direction)
        if not path.exists():
            run_batches(engine, proc, ConvertedQueue, path, split, args.direction, 0, 8, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=FAMILIES)
    parser.add_argument("--direction", choices=("en-zh", "zh-en"), default="en-zh")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--converted", type=Path, default=Path("G:/mt-lab/ref/converted"))
    parser.set_defaults(receipts=ROOT / "conversion", dtype="float32", inter=1, intra=2)
    options = parser.parse_args()
    if options.direction == "zh-en" and options.model == "marian":
        parser.error("The Marian en-zh checkpoint only supports English to Chinese")
    if options.model:
        OUTPUT.mkdir(exist_ok=True, parents=True)
        with exclusive(OUTPUT / (options.model + ".lock")):
            measure(options)
    else:
        for family in FAMILIES:
            if family == "marian" and options.direction == "zh-en":
                continue
            subprocess.run([sys.executable, "-X", "utf8", "-B", __file__, "--model", family,
                            "--direction", options.direction, "--weights", str(options.weights),
                            "--converted", str(options.converted)], check=True)
