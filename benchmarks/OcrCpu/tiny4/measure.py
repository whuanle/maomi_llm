"""Compare Tiny on identical tensors. Reserve the four physical cores for one run at a time."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def run(build, mode, turn, dump=False):
    template = lab / "p2/recheck/det" / f"{mode}-{turn}"
    if dump:
        template = lab / "det" / f"{mode}-3"
    spec = json.loads((template / "command.json").read_bytes())
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", OPENBLAS_NUM_THREADS="1", **spec["overrides"])
    cmd = spec["args"]
    dest = args.out / f"{build}-{mode}-{turn}"
    if mode == "ov":
        cmd[cmd.index("--out") + 1] = str(dest)
    else:
        cmd[1] = str(runners[build])
        cmd[5] = str(dest)
        enabled = str(int(mode == "stock"))
        env.update(OCR_DET_PERMITS="4", OCR_DUMP=str(int(dump)),
                   DOTNET_TieredCompilation=enabled, DOTNET_ReadyToRun=enabled)
    dest.mkdir()
    settings = {k: v for k, v in env.items() if k in (
        "DOTNET_PROCESSOR_COUNT", "DOTNET_TieredCompilation", "DOTNET_ReadyToRun",
        "OCR_DET_PERMITS", "OCR_MIN_WORKERS", "OCR_DUMP", "OPENBLAS_NUM_THREADS")}
    (dest / "command.json").write_text(json.dumps(dict(args=cmd, settings=settings), indent=2))
    with (dest / "run.log").open("wb") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    info = json.loads((dest / "summary.json").read_bytes())
    rows = [json.loads(line) for line in (dest / "rows.jsonl").read_bytes().splitlines()]
    ids = [json.loads(line)["id"] for line in (template / "rows.jsonl").read_bytes().splitlines()]
    if (len(ids) != 100 or info["success"] != 100 or [r["id"] for r in rows] != ids
            or any(r["error"] for r in rows) or info["workers"] != 4
            or info.get("permits", 4) != 4 or info.get("remaining", 0)):
        raise ValueError(dest)
    if dump:
        for index in range(100):
            name = f"output/{index:06d}.bin"
            data = (dest / name).read_bytes()
            if len(data) != 640*640*4 or data != (template / name).read_bytes():
                raise ValueError((dest, name))
        print(mode, "40,960,000 values match", flush=True)
        return
    times = sorted(row["ms"] for row in rows)
    report = dict(build=build, mode=mode, turn=turn, rate=info.get("rate") or info["throughput"],
                  p50=times[49], p95=times[94], cpu_ms=(info.get("cpuMs") or info["cpu_ms"])/100,
                  peak_mib=(info.get("peak") or info["peak_rss"])/2**20, reserved=info.get("controlled"))
    print(build, mode, turn, *(round(report[k], 2) for k in ("rate", "p95", "cpu_ms", "peak_mib")), flush=True)
    return report


parser = argparse.ArgumentParser()
parser.add_argument("runner", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
parser.add_argument("--base", type=Path, help="Previous model with the same benchmark runner")
parser.add_argument("--legacy", type=Path, help="Optional control with the previous input loader")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
lab = args.lab
runners = {"base": args.base or lab / "p2/win-ocr/Runner.dll",
           "new": args.runner, "legacy": args.legacy}
lock = lab / "formal.lock"
psutil.Process().cpu_affinity([0, 2, 4, 6])
jobs = [("base", "stock"), ("new", "stock"), ("base", "jit"), ("new", "jit")]
jobs.append(("reference", "ov"))
if args.legacy:
    jobs.append(("legacy", "jit"))
records = []
for turn in range(3):
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(.4)
    try:
        for build, mode in (jobs[::-1] if turn == 1 else jobs[turn:] + jobs[:turn]):
            records.append(run(build, mode, turn))
    finally:
        lock.rmdir()
    time.sleep(1.2)
psutil.Process().cpu_affinity([8, 10])
for mode in ("stock", "jit"):
    run("new", mode, 3, True)
with (args.out / "rounds.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
