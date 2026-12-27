"""Alternate fresh Windows JIT and AVX2 NativeAOT runs on the same four P cores."""
import subprocess
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import CPUS, ENV, LAB, rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Embedding.Cpu"))
from run import models, root

psutil.Process().cpu_affinity(CPUS)
lab = LAB / "p2"
versions = {"jit": ["dotnet", LAB / "embed/Embedding.Cpu.dll"],
            "aot": [lab / "avx2/Embedding.Cpu.exe"]}
label = sys.argv[1] if len(sys.argv) > 1 else "windows"
if label == "pool":
    versions = {"aot": versions["aot"], "managed": [lab / "managed/Embedding.Cpu.exe"]}
elif label == "candidate":
    versions = {"jit": versions["jit"], "managed": [lab / "managed/Embedding.Cpu.exe"],
                "new-aot": [lab / "new-managed/Embedding.Cpu.exe"],
                "new-jit": ["dotnet", lab / "new-jit/Embedding.Cpu.dll"]}
elif label != "windows":
    raise ValueError(label)
folder = lab / label
lock = LAB / "formal.lock"
for index, model in enumerate(models[:6]):
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(2)
    try:
        for turn in range(3):
            source = LAB / "embedding" / model / f"query1/maomi-{turn}/input.tsv"
            for name in rotate(list(versions), turn + index):
                dest = folder / model / f"{name}-{turn}"
                if (dest / "done").exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                cmd = [*versions[name], model, root / model / "model.safetensors", source,
                       "1", "1", dest / "output", "55", "packed"]
                with (dest / "time.csv").open("w") as file:
                    subprocess.run(cmd, check=True, stdout=file, env=ENV | {"DOTNET_ReadyToRun": "0"})
                (dest / "done").touch()
        print(model, flush=True)
    finally:
        lock.rmdir()
    time.sleep(3)
