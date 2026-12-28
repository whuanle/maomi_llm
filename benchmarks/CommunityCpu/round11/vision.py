"""Run the same end-to-end detector on preloaded JPEGs on either host."""
import argparse
import os
from pathlib import Path
import subprocess


def measure(root, decoder, count, versions, group):
    if os.name == "nt":
        import psutil
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        assets = Path("G:/maomi-vision/artifacts")
    else:
        os.sched_setaffinity(0, {0, 2, 4, 6})
        assets = root
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for turn in range(3):
        manifest = f"test{turn if count == 100 else 0}.txt"
        offset = turn % len(versions)
        for version in versions[offset:] + versions[:offset]:
            dest = root / group / f"{decoder}-{count}" / f"{version}-{turn}"
            if (dest / "done").is_file():
                continue
            engine = "ort" if version == "ort" else "managed"
            folder = root / ("base" if version == "ort" else version) / "vision"
            app = (["dotnet", folder / "Maomi.LLM.VisionCpu.dll"] if os.name == "nt" else
                   [folder / "Maomi.LLM.VisionCpu"])
            subprocess.run([*app, assets / "yolov8n", assets / "coco", manifest, dest, engine, "4", "1",
                            str(count), "0.25", "0.45", decoder], env=env, check=True, timeout=180)
            (dest / "done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("decoder", choices=["skia", "adapter", "reuse"])
    parser.add_argument("count", type=int, choices=[100, 1000])
    parser.add_argument("--versions", nargs="+", default=["base", "ort", "trial"])
    parser.add_argument("--group", default="vision")
    args = parser.parse_args()
    measure(args.root.resolve(), args.decoder, args.count, args.versions, args.group)
