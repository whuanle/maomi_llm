"""Check the retained detector with the updated runtime after dropping the SIMD experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys


def verify_boxes(root, case, turn, windows):
    dest = root / "retained" / f"{case}-{turn}"
    if case == "short":
        base = (root / "yolo/batch1" / f"{turn}-old" if windows else
                root / "measured/yolo" / f"base-{turn}")
    else:
        base = root / "long" / f"base-{turn}"
    files = []
    with (dest / "boxes.jsonl").open() as current, (base / "boxes.jsonl").open() as original:
        for left, right in zip(current, original, strict=True):
            a, b = json.loads(left), json.loads(right)
            if a["File"] != b["File"] or a["Boxes"] != b["Boxes"]:
                raise ValueError((dest, a["File"]))
            files.append(a["File"])
    if len(files) != (100 if case == "short" else 1000):
        raise ValueError(dest)
    return files


def main(root):
    if os.name == "nt":
        import psutil
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        assets = Path("G:/maomi-vision/artifacts")
        command = ["dotnet", root / "final/vision/Maomi.LLM.VisionCpu.dll"]
        cases = [("short", "skia", 100)]
    else:
        os.sched_setaffinity(0, {0, 2, 4, 6})
        assets = root
        command = [root / "final/vision/Maomi.LLM.VisionCpu"]
        cases = [("short", "skia", 100), ("long", "skia", 1000), ("reuse", "reuse", 1000)]
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for case, decoder, count in cases:
        for turn in range(3):
            dest = root / "retained" / f"{case}-{turn}"
            manifest = f"test{turn}.txt" if count == 100 else "test0.txt"
            images = assets / ("coco" if count == 100 else "coco-long")
            subprocess.run([*command, assets / "yolov8n", images, manifest, dest, "managed", "4", "1",
                            str(count), "0.25", "0.45", decoder], env=env, check=True)
            verify_boxes(root, case, turn, os.name == "nt")
            (dest / "done").touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
