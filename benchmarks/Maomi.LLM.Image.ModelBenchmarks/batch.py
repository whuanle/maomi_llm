"""Run from a working directory containing win/ or linux/, images/ and models/."""
import hashlib
import platform
import subprocess
from pathlib import Path

win = platform.system() == "Windows"
host = "intel" if win else "amd"
folder = Path("win" if win else "linux")
exe = folder / ("Maomi.LLM.Image.ModelBenchmarks" + (".exe" if win else ""))
model = Path("models/rec-f32.gguf")
reports = Path("reports")
reports.mkdir(exist_ok=True)
with (reports/f"{host}-hashes.txt").open("w") as f:
    for p in sorted([model, *Path("images").glob("ocr-*/*.jpg"), *Path("images").glob("ocr-*/*.txt")]):
        print(p.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest(), file=f)

modes = ["single", "1", "2", "4", "8"]
for r in range(4):
    order = modes if r < 2 else modes[2:]+modes[:2]
    for group in ["native", "large"]:
        for mode in (order if r % 2 == 0 else reversed(order)):
            out = reports / f"{host}-{group}-{mode}-{r}.json"
            print(out, flush=True)
            subprocess.run([exe, "ocr-batch", model, f"images/ocr-{group}", mode, out], check=True)
