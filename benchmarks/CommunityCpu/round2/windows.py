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
parser.add_argument("--documents", action="store_true", help="Replay the three long-input cases at four requests.")
parser.add_argument("--compare-jit", type=Path, help="New JIT DLL for a paired replay.")
parser.add_argument("--baseline", type=Path, help="Baseline JIT DLL (defaults to the round 2 build).")
parser.add_argument("--series", default="r3", help="Comparison directory under CPU_LAB.")
parser.add_argument("--reverse", action="store_true", help="Repeat the JIT comparison in reverse order.")
args = parser.parse_args()
if (args.reverse or args.baseline or args.series != "r3") and not args.compare_jit:
    parser.error("--reverse, --baseline and --series require --compare-jit")
if args.documents and not (args.four and args.compare_jit):
    parser.error("--documents requires --four and --compare-jit")
four = args.four
root = LAB / (args.series if args.compare_jit else "r2")
output = root / ("four" if four else "windows")
if args.documents:
    output = root / "windoc"
if args.reverse:
    output = output.with_name(output.name + "-reverse")
engines = ["jit", "ort", "ov"] if four else ["old-aot", "ort", "jit", "ov", "aot"]
if args.compare_jit:
    engines = ["base", "ort", "jit", "ov"]
lock = LAB / "formal.lock"
psutil.Process().cpu_affinity(CPUS)
workload = "doc4" if args.documents else "query4" if four else "query1"
selection = [models[i] for i in (5, 1, 3)] if args.documents else models[:6]
for idx, model in enumerate(selection):
    for turn in range(3):
        source = LAB / "embedding" / model / workload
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
                        command[1] = args.baseline or LAB / "r2/embed/Embedding.Cpu.dll"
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
