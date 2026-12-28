"""Stage next to linux.py. Run test0's full 1,000 images in each process."""
from pathlib import Path
import subprocess

from linux import ROOT  # Applies the same affinity and runtime settings as the short runs.


def measure(folder, decoder):
    names = (ROOT / "coco-long/test0.txt").read_text().splitlines()
    if len(names) != 1000 or len(set(names)) != 1000:
        raise ValueError("Expected 1,000 distinct COCO images")
    versions = ["base", "ort", "candidate"]
    for turn in range(3):
        for engine in versions[turn:] + versions[:turn]:
            dest = Path(folder) / f"{engine}-{turn}"
            if (dest / "done").exists():
                continue
            app = "base" if engine == "ort" else engine
            kind = "ort" if engine == "ort" else "managed"
            command = [ROOT / app / "vision/Maomi.LLM.VisionCpu", "yolov8n", "coco-long",
                       "test0.txt", dest, kind, "4", "1", "1000", "0.25", "0.45", decoder]
            subprocess.run(command, check=True)
            (dest / "done").touch()


if __name__ == "__main__":
    measure("long", "skia")
    measure("reuse", "reuse")
