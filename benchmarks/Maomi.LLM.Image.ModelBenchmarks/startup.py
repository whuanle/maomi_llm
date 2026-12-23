"""Run from a directory containing before/, final/, images/ and models/."""
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

win = platform.system() == "Windows"
command = "ocr-steady" if "--steady" in sys.argv else "ocr-start"
host = "intel" if win else "amd"
app = "Maomi.LLM.Image.ModelBenchmarks"
model = Path("models/rec-f32.gguf")
images = Path("images/ocr-native")
reports = Path("reports")
reports.mkdir(exist_ok=True)
variants = ["before", "final"]
with (reports / f"{host}-inputs.txt").open("w") as f:
    for p in sorted([model, *images.glob("*.jpg"), *images.glob("*.txt")]):
        print(p.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest(), file=f)
with (reports / f"{host}-builds.txt").open("w") as f:
    for variant in variants:
        for p in sorted(Path(variant).glob("Maomi.*.dll")):
            print(p.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest(), file=f)

for mode in ["8", "4", "single"]:
    for r in range(4):
        for variant in (variants if r % 2 == 0 else reversed(variants)):
            out = reports / f"{host}-{mode}-{variant}-{r}.json"
            print(out, flush=True)
            exe = Path(variant) / (app + (".exe" if win else ""))
            subprocess.run([exe, command, model, images, mode, out], check=True)
