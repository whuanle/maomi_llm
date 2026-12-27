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
parser.add_argument("--compare-jit", type=Path, help="Compare a new JIT DLL with the round 2 build in r3.")
parser.add_argument("--reverse", action="store_true", help="Repeat the JIT comparison in reverse order.")
args = parser.parse_args()
if args.reverse and not args.compare_jit:
    parser.error("--reverse requires --compare-jit")
four = args.four
root = LAB / ("r3" if args.compare_jit else "r2")
output = root / ("four" if four else "windows")
if args.reverse:
    output = output.with_name(output.name + "-reverse")
engines = ["jit", "ort", "ov"] if four else ["old-aot", "ort", "jit", "ov", "aot"]
if args.compare_jit:
    engines = ["base", "ort", "jit", "ov"]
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
            order = rotate(engines, idx + (turn if args.compare_jit else 2 * turn))
            if args.reverse:
                order.reverse()
            for name in order:
                dest = output / model / f"{name}-{turn}"
                engine = name if name in ("ort", "ov") else "maomi"
                spec = json.loads((source / f"{engine}-{turn}" / "command.json").read_bytes())
                command = spec["args"]
                if engine == "maomi":
                    command[7] = dest / "output"
                    if name == "base":
                        command[1] = LAB / "r2/embed/Embedding.Cpu.dll"
                    elif name == "jit":
                        command[1] = args.compare_jit or root / "embed/Embedding.Cpu.dll"
                    else:
                        binary = LAB / "p2/new-managed" if name == "old-aot" else root / "aot"
                        command[:2] = [binary / "Embedding.Cpu.exe"]
                else:
                    command[4] = dest
                run(dest, command, **spec["overrides"])
        finally:
            lock.rmdir()
        time.sleep(.8)
