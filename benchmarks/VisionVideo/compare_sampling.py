"""Compare two VisionVideo builds using identical 1080p file inputs and CPU masks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_frames(folder):
    with (folder / "frames-0.csv").open(newline="") as stream:
        return [(row["epoch"], row["sequence"], row["pts"], row["boxes"])
                for row in csv.DictReader(stream) if row["event"] == "Frame"]


def measure(args, build, scene, repeat, mode):
    binary = getattr(args, build) / "Maomi.LLM.VisionVideo.dll"
    clip = args.clips / f"MOT17-{scene}-SDP-1080p.mp4"
    out = args.output / f"{scene}-{mode}-{repeat}-{build}"
    out.mkdir()
    threads = str(int(args.mask, 16).bit_count())
    command = ["dotnet", str(binary), "--mask", args.mask, "--input", str(clip),
               "--output", str(out), "--model", str(args.model), "--mode", mode,
               "--fps", str(args.fps), "--boxes", "1", "--warmup", "5",
               "--threads", threads, "--decoder-threads", "1"]
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT=threads)
    (out / "command.json").write_text(json.dumps(command, indent=2))
    with (out / "run.log").open("w") as log:
        subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads((out / "summary.json").read_text())
    camera = report["Cameras"][0]
    phases = camera["Phases"]
    stats = camera["Statistics"] or {}
    if stats.get("CurrentOwnedFrames", 0) or stats.get("CurrentOwnedBytes", 0):
        raise RuntimeError(f"Unreleased frames in {out}")
    return out, dict(scene=scene, mode=mode, repeat=repeat, build=build,
                     decoded=phases["Decoded"], converted=phases["Converted"],
                     output=camera["Output"], peak_owned=stats.get("PeakOwnedBytes", ""),
                     allocated=report["Allocated"], seconds=report["Seconds"], cpu_ms=report["CpuMs"],
                     convert_ms=round(phases["ConvertMs"] / phases["Converted"], 6),
                     preprocess_ms=round(phases["PreprocessMs"] / camera["Output"], 6),
                     boxes=len((out / "boxes-0.csv").read_bytes().splitlines()) - 1,
                     boxes_sha256=digest(out / "boxes-0.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "output", "model"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--clips", type=Path, default=Path("artifacts/video/clips"))
    parser.add_argument("--mask", default="f0000")
    parser.add_argument("--scenes", default="02,03,04,11")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--modes", default="detect,rgb")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    builds = ["control", "candidate"]
    hashes = {name: {p.name: digest(p) for p in sorted(getattr(args, name).glob("Maomi.LLM.*.dll"))}
              for name in builds}
    hashes["clips"] = {scene: digest(args.clips / f"MOT17-{scene}-SDP-1080p.mp4")
                       for scene in args.scenes.split(",")}
    hashes["model"] = digest(args.model / "yolov8n.onnx")
    hashes["environment"] = {"DOTNET_TieredCompilation": "0", "mask": args.mask,
                             "DOTNET_PROCESSOR_COUNT": int(args.mask, 16).bit_count()}
    (args.output / "builds.json").write_text(json.dumps(hashes, indent=2))
    with (args.output / "pairs.csv").open("w", newline="") as stream:
        writer = None
        for repeat in range(1, args.rounds + 1):
            for index, scene in enumerate(args.scenes.split(",")):
                order = builds if (repeat + index) % 2 else builds[::-1]
                for mode in args.modes.split(","):
                    first, second = [measure(args, name, scene, repeat, mode) for name in order]
                    if (read_frames(first[0]) != read_frames(second[0]) or
                            first[1]["boxes_sha256"] != second[1]["boxes_sha256"]):
                        raise RuntimeError(f"Frame or detection mismatch in {first[0]} and {second[0]}")
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=first[1].keys())
                        writer.writeheader()
                    writer.writerows([first[1], second[1]])
                    stream.flush()
                    print(scene, repeat, mode, "matched", first[1]["output"], "frames", flush=True)


if __name__ == "__main__":
    main()
