"""Run the paired benchmark in a prepared directory on Windows x64 or Linux x64."""
import json
from pathlib import Path
import subprocess
import sys

win = sys.platform == "win32"
host = "intel" if win else "amd"
exe = Path("win/Maomi.LLM.Image.ModelBenchmarks.exe" if win
           else "linux/Maomi.LLM.Image.ModelBenchmarks").resolve()
for group in ["yolo-2", "yolo-4", "yolo-native", "ocr-native", "ocr-large"]:
    model = group.split("-")[0]
    path = "models/yolov8n" if model == "yolo" else "models/rec-f32.gguf"
    for i in range(4):
        for mode in ["full", "scaled"][::1 if i % 2 == 0 else -1]:
            out = f"reports/{host}-{group}-{mode}-{i}.json"
            subprocess.run([exe, model, path, "images/" + group, mode, out], check=True)
            report = json.loads(Path(out).read_text(encoding="utf-8"))
            assert report["Count"] == len(list(Path("images/" + group).glob("*.jpg")))
