"""Replay Windows community commands with the integrated CPU kernels."""
import json
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import CPUS, LAB, rotate, run
from embedding import models

ROOT = LAB / "p2"
OUT = ROOT / "recheck"


def launch(job, engine, turn):
    source = LAB / job / f"{engine}-{turn}"
    dest = OUT / job / f"{engine}-{turn}"
    receipt = json.loads((source / "command.json").read_bytes())
    cmd = receipt["args"]
    env = receipt["overrides"]
    if job == "yolo":
        cmd[1] = ROOT / "win-vision/Maomi.LLM.VisionCpu.dll"
        cmd[5] = dest
        env["DOTNET_ReadyToRun"] = "1"
    elif job == "det":
        if engine == "ov":
            cmd[cmd.index("--out")+1] = dest
        else:
            cmd[1] = ROOT / "win-ocr/Runner.dll"
            cmd[5] = dest
            env["OCR_DET_PERMITS"] = "4"
    elif engine == "maomi":
        cmd[1] = ROOT / "new-jit/Embedding.Cpu.dll"
        cmd[7] = dest / "output"
    else:
        cmd[4] = dest
    run(dest, cmd, **env)


def jobs():
    yield "yolo", ["managed", "ort"]
    yield "det", ["stock", "jit", "ov"]
    for scenario in ["query1", "query4", "doc4", "batch8"]:
        for name in models[:6]:
            if scenario == "batch8" and name == "multilingual-e5-small":
                continue
            yield f"embedding/{name}/{scenario}", ["maomi", "ort", "ov"]


if __name__ == "__main__":
    psutil.Process().cpu_affinity(CPUS)
    lock = LAB / "formal.lock"
    for job, engines in jobs():
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                time.sleep(.5)
        try:
            for turn in range(3):
                for engine in rotate(engines, turn):
                    launch(job, engine, turn)
        finally:
            lock.rmdir()
        time.sleep(.5)
