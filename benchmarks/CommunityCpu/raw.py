"""Run VisionCpu's saved-tensor comparison with the independent export and local checkpoint."""
import os
import subprocess
import sys

import psutil

from matrix import ASSETS, BENCH, CPUS, LAB, OCR, VISION, rotate, run

psutil.Process().cpu_affinity(CPUS)
os.chdir(VISION.parent)
doc = ASSETS / "vision-doc-09-2d86c"
checkpoint = doc / "yolov8n.pt"
output = LAB / "raw"
source = BENCH / "VisionCpu"
for turn in range(3):
    for engine in rotate(["accept", "ort-accept", "openvino", "ort", "pytorch", "ncnn", "opencv"], turn * 2):
        dest = output / f"{engine}-{turn}"
        if engine in ("accept", "ort-accept"):
            backend = "managed" if engine == "accept" else "ort"
            run(dest, ["dotnet", LAB / "vision/Maomi.LLM.VisionCpu.dll", VISION / "yolov8n", VISION / "coco",
                       f"test{turn}.txt", dest, backend, 4, 1, 100, .25, .45, "raw", 5])
        else:
            python = OCR / "reference/venv/Scripts/python.exe" if engine == "ort" else sys.executable
            run(dest, [python, "-B", source / "reference.py", engine, turn, "--pt", checkpoint,
                       "--root", output, "--cpu", "0,2,4,6", "--threads", 4, "--count", 100])
subprocess.run([sys.executable, "-B", source / "verify_reference.py", doc / "yolov8n-onnx/yolov8n.onnx",
                checkpoint, "--root", output], check=True)
