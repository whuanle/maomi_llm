"""Linux repro directory contains base/Runner, release/Runner, qingyi, ct2.py, corpus.py and data."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import strftime

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.sched_setaffinity(0, {0, 1, 2, 3})
os.environ["DOTNET_TieredCompilation"] = "0"
PAIRS = ("en-zh", "zh-en")


def reference(pair, split, clients, cycle, inter, intra):
    destination = Path("out") / split
    path = destination / f"ct2.{split}.{pair}.b2.w{inter}x{intra}.c{clients}.r{cycle}.json"
    if not path.exists():
        subprocess.run([sys.executable, "-B", "ct2.py", "--model", "qingyi", "--out", destination,
                        "--pairs", pair, "--cpus", "0,1,2,3", "--split", split, "--rounds", str(cycle),
                        "--fifo", "--inter", str(inter), "--intra", str(intra), "--clients", str(clients)],
                       check=True)
    return json.loads(path.read_bytes())["summary"]


def native(pair, split, clients, cycle, build):
    rows = Path(f"data/{split}.{pair}.jsonl").read_bytes().splitlines()
    random.Random(20261223 + cycle).shuffle(rows)
    workers = min(clients, 4)
    dest = Path("out") / split
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"qingyi.{pair}.{split}{len(rows)}.b2.c{clients}.w{workers}.r{cycle}.{build}.json"
    if path.exists():
        return
    manifest = Path("sample.jsonl")
    manifest.write_bytes(b"\n".join(rows) + b"\n")
    subprocess.run([f"./{build}/Runner", "qingyi", "qingyi/model.bin", manifest, f"data/warmup.{pair}.jsonl",
                    path.with_suffix(".tmp"), str(clients), str(workers), "15", "2", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    path.with_suffix(".tmp").replace(path)
    s = json.loads(path.read_bytes())["summary"]
    print(strftime("%H:%M:%S"), path.name, s["success"], s["rate"], s["p95"], flush=True)


def select(clients):
    trials = [(1, 4), (1, 2), (1, 1)] if clients == 1 else [(4, 1), (2, 2), (1, 4)]
    rates = {}
    for inter, intra in trials:
        result = [reference(pair, "tune", clients, 0, inter, intra) for pair in PAIRS]
        assert all(r["success"] == 40 for r in result)
        rates[(inter, intra)] = 80 / sum(r["seconds"] for r in result)
    return max(rates, key=rates.get)


if __name__ == "__main__":
    choices = {8: select(8), 1: select(1)}
    choices[32] = choices[8]
    Path("out/choices.json").write_text(json.dumps(choices))
    for clients in (8, 1, 32):
        for pair in PAIRS:
            for cycle in range(3):
                builds = ["base", "release", "ct2"]
                for build in builds[cycle:] + builds[:cycle]:
                    if build == "ct2":
                        reference(pair, "dev", clients, cycle, *choices[clients])
                    else:
                        native(pair, "dev", clients, cycle, build)
    for pair in PAIRS:
        reference(pair, "devtest", 8, 0, *choices[8])
        for build in ("base", "release"):
            native(pair, "devtest", 8, 0, build)
