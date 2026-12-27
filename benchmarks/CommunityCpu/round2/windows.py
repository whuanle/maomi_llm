"""Run old/new NativeAOT, current JIT and both CPU references with the same frozen texts."""
import argparse
import json
from pathlib import Path
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import CPUS, LAB, rotate, run
from embedding import models

parser = argparse.ArgumentParser()
parser.add_argument("--four", action="store_true", help="Use four independent requests on the same model.")
four = parser.parse_args().four
root = LAB / "r2"
output = root / ("four" if four else "windows")
engines = ["jit", "ort", "ov"] if four else ["old-aot", "ort", "jit", "ov", "aot"]
lock = LAB / "formal.lock"
psutil.Process().cpu_affinity(CPUS)
for idx, model in enumerate(models[:6]):
    for turn in range(3):
        source = LAB / "embedding" / model / ("query4" if four else "query1")
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                time.sleep(.45)
        try:
            for name in rotate(engines, idx + 2*turn):
                dest = output / model / f"{name}-{turn}"
                engine = name if name in ("ort", "ov") else "maomi"
                spec = json.loads((source / f"{engine}-{turn}" / "command.json").read_bytes())
                command = spec["args"]
                if engine == "maomi":
                    command[7] = dest / "output"
                    if name == "jit":
                        command[1] = root / "embed/Embedding.Cpu.dll"
                    else:
                        binary = LAB / "p2/new-managed" if name == "old-aot" else root / "aot"
                        command[:2] = [binary / "Embedding.Cpu.exe"]
                else:
                    command[4] = dest
                run(dest, command, **spec["overrides"])
        finally:
            lock.rmdir()
        time.sleep(.8)
