"""Compare all three 100-image YOLO runs before postprocessing, outside the timed runs."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile


def verify(root, assets):
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for turn in range(3):
        name = f"test{turn}.txt"
        images = (assets / "coco" / name).read_text().splitlines()[:100]
        if len(set(images)) != 100:
            raise ValueError(name)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for engine in ("base", "candidate"):
                folder = root / engine / "vision"
                command = (["dotnet", folder / "Maomi.LLM.VisionCpu.dll"] if os.name == "nt"
                           else [folder / "Maomi.LLM.VisionCpu"])
                subprocess.run([*command, assets / "yolov8n", assets / "coco", name, Path(tmp) / engine,
                                "managed", "4", "1", "100", "0.25", "0.45", "skia", "100"],
                               env=env, check=True, stdout=subprocess.DEVNULL)
            for kind, elements in (("input", 3 * 640 * 640), ("output", 84 * 8400)):
                digest = sha256()
                for image in images:
                    file = f"{image}.{kind}"
                    before = (Path(tmp) / "base" / file).read_bytes()
                    after = (Path(tmp) / "candidate" / file).read_bytes()
                    if len(before) != elements * 4 or before != after:
                        raise ValueError(file)
                    digest.update(after)
                yield turn, kind, len(images), elements * len(images), digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    rows = list(verify(args.root, args.assets))
    with (args.root / "tensors.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["turn", "tensor", "images", "exact_floats", "sha256"])
        writer.writerows(rows)
