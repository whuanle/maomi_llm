"""Run a bounded set of offline/RTSP jobs. Run from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("artifacts/video")
TOOLS = Path(__file__).resolve().parent


def run_case(args, build, out, streams, fps, height, mode):
    binary = ROOT / build / "Maomi.LLM.VisionVideo.dll"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(out)
    cmd = ["dotnet", str(binary), "--model", args.model, "--threads", str(args.threads),
           "--decoder-threads", str(args.decoder_threads), "--streams", str(streams),
           "--fps", str(fps), "--mode", mode, "--output", str(out), "--queue", str(args.queue),
           "--age-ms", str(args.age_ms), "--consumer-ms", str(args.consumer_ms),
           "--width", str(args.width), "--height", str(args.max_height),
           "--boxes", str(int(args.boxes)), "--frames", str(args.frames)]
    if args.mask:
        cmd += ["--mask", args.mask]
    suffix = "h264" if args.annex_b else "mp4"
    clips = [str(ROOT / "clips" / f"MOT17-{scene}-SDP-{height}p.{suffix}") for scene in args.scenes.split(",")]
    server = None
    env = os.environ.copy()
    env["DOTNET_TieredCompilation"] = "0"
    identity = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(binary.parent.glob("Maomi.LLM.*.dll"))}
    identity["DOTNET_TieredCompilation"] = env["DOTNET_TieredCompilation"]
    if "MAOMI_YOLO_WINDOWS_HIGH_QOS" in env:
        identity["MAOMI_YOLO_WINDOWS_HIGH_QOS"] = env["MAOMI_YOLO_WINDOWS_HIGH_QOS"]
    (out / "build.json").write_text(json.dumps(identity, indent=2))
    if args.mask:
        env["DOTNET_PROCESSOR_COUNT"] = str(int(args.mask, 16).bit_count())
    with (out / "run.log").open("w") as log, (out / "replay.log").open("w") as server_log:
        try:
            if args.live:
                replay = [sys.executable, str(TOOLS / "replay.py"), *clips, "--port", "0",
                          "--log", str(out / "sent.csv"), "--disconnect", str(args.disconnect),
                          "--jitter-ms", str(args.jitter_ms), "--pause-every", str(args.pause_every),
                          "--pause-ms", str(args.pause_ms), "--fps", str(args.input_fps)]
                if getattr(args, "stagger_ms", 0):
                    replay += ["--stagger-ms", str(args.stagger_ms)]
                if args.server_cpus:
                    replay += ["--cpus", args.server_cpus]
                server = subprocess.Popen(replay, stdout=subprocess.PIPE, stderr=server_log, text=True)
                address = server.stdout.readline().strip()
                if not address.startswith("rtsp://127.0.0.1:"):
                    raise RuntimeError("RTSP server failed. See replay.log")
                cmd += ["--seconds", str(args.seconds), "--input", address.rsplit("/", 1)[0] + "/{id}"]
            else:
                cmd += ["--input", args.file or clips[0]]
            (out / "command.json").write_text(json.dumps(dict(args=vars(args), command=cmd), indent=2))
            start = time.monotonic()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    timeout=args.seconds + 120 if args.live else 1800)
            print(out, result.returncode, round(time.monotonic() - start, 2), flush=True)
            return result.returncode
        finally:
            if server:
                server.terminate()
                server.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--builds", default="current")
    parser.add_argument("--mask")
    parser.add_argument("--server-cpus")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--annex-b", action="store_true", help="Use Annex B files with AUD inserted on the replay host")
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--scenes", default="03,04,11")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--file")
    inputs.add_argument("--ordered", action="store_true", help="Replay the evaluation split from order.json")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--input-fps", type=int, default=30)
    parser.add_argument("--matrix", default="1x5", help="Comma-separated stream count x target FPS")
    parser.add_argument("--resolutions", default="1080")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--max-height", type=int, default=1080)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--decoder-threads", type=int, default=1)
    parser.add_argument("--modes", default="detect")
    parser.add_argument("--queue", type=int, default=1)
    parser.add_argument("--age-ms", type=int, default=750)
    parser.add_argument("--consumer-ms", type=int, default=0)
    parser.add_argument("--disconnect", type=int, default=0)
    parser.add_argument("--stagger-ms", type=float, default=0)
    parser.add_argument("--jitter-ms", type=int, default=0)
    parser.add_argument("--pause-every", type=int, default=0)
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--boxes", action="store_true")
    config = parser.parse_args()
    failed = 0
    if config.ordered:
        if config.live or config.resolutions != "1080":
            parser.error("--ordered is for original-size offline files")
        rounds = json.loads((ROOT / "order.json").read_text())["rounds"]
        if config.rounds > len(rounds):
            parser.error("Not enough rounds in order.json")
    for i in range(config.rounds):
        builds = config.builds.split(",")
        if i % 2:
            builds.reverse()
        for source in rounds[i] if config.ordered else [None]:
            output = ROOT / config.name
            if source:
                config.file = str(ROOT / "clips" / source)
                output = output / source
            for resolution in config.resolutions.split(","):
                label = "original" if source else f"{resolution}p"
                for setting in config.matrix.split(","):
                    cameras, target = map(int, setting.split("x"))
                    for stage in config.modes.split(","):
                        for variant in builds:
                            folder = output / f"{variant}-{stage}-{label}-{setting}-r{i + 1}"
                            failed += int(run_case(config, variant, folder, cameras, target, resolution, stage) != 0)
    sys.exit(1 if failed else 0)
