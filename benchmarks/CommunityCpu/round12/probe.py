"""Replay the same inputs for each build and record whole-process memory outside the runner."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

if os.name == "nt":
    import psutil
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from translation import LAB, REF, WEIGHTS
    ROOT = LAB / "r12/win"
    DATA = REF / "data"
    TRANSLATIONS = {name: (path, "pool" if name == "marian" else "default")
                    for name, path in WEIGHTS.items() if name != "qingyi"}
else:
    from linux import ROOT, TRANSLATIONS
    DATA = ROOT / "translation/data"


def measure(command, dest):
    with (dest / "samples.csv").open("w", newline="") as stream, (dest / "run.log").open("wb") as log:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seconds", "rss_bytes"])
        start = time.monotonic()
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as proc:
            if os.name == "nt":
                child = psutil.Process(proc.pid)
            else:
                statm = Path(f"/proc/{proc.pid}/statm")
                page = os.sysconf("SC_PAGE_SIZE")
            while proc.poll() is None:
                if os.name == "nt":
                    try:
                        rss = child.memory_info().rss
                    except psutil.NoSuchProcess:
                        break
                else:
                    try:
                        rss = int(statm.read_text().split()[1]) * page
                    except (ProcessLookupError, FileNotFoundError):
                        break
                if rss:
                    writer.writerow([time.monotonic() - start, rss])
                time.sleep(.1)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)


def replay(group, version, family, turn, holdout):
    folder = ROOT / group / family / f"{version}-{turn}"
    if (folder / "done").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    build = "base" if version == "export" else version
    if os.name == "nt":
        app = ROOT / build / "bin"
        runner = ["dotnet", app / "Runner.dll"]
    else:
        app = ROOT / build / "mt"
        runner = [app / "Runner"]
    source = DATA / "devtest.en-zh.jsonl"
    if not holdout:
        rows = (DATA / "dev.en-zh.jsonl").read_bytes().splitlines()
        random.Random(20261223 + turn).shuffle(rows)
        source = folder / "input.jsonl"
        source.write_bytes(b"\n".join(rows) + b"\n")
    weights, layout = TRANSLATIONS[family]
    if version == "export":
        weights = Path(weights).parent / "maomi-m2m100-f32/model.safetensors"
    report = folder / "results.json"
    command = [*runner, family, ROOT / weights, source, DATA / "warmup.en-zh.jsonl",
               report, "8", "8", "85", "1", "4", layout]
    runtime = sha256((app / "Maomi.LLM.Runtime.dll").read_bytes()).hexdigest()
    (folder / "command.json").write_text(json.dumps(dict(args=list(map(str, command)), runtime=runtime)))
    measure(command, folder)
    s = json.loads(report.read_bytes())["summary"]
    if s["count"] != (1012 if holdout else 100) or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
        raise ValueError(folder)
    (folder / "done").touch()
    print(group, family, version, turn, round(s["rate"], 3), round(s["p95"], 1), round(s["loadMs"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("family", choices=list(TRANSLATIONS))
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if os.name == "nt":
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        os.environ.update(DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    for turn in range(args.turns):
        offset = turn % len(args.versions)
        for version in args.versions[offset:] + args.versions[:offset]:
            replay(args.group, version, args.family, turn, args.holdout)
