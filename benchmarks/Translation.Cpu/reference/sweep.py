"""Sweep CPU configurations in isolated processes, then replay each selected setting."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def execute(args, split, workers, threads, clients, rounds, beam=2):
    directory = args.out / split
    directory.mkdir(exist_ok=True, parents=True)
    params = [sys.executable, "-X", "utf8", str(ROOT / "ct2.py"), "--cpus", args.cpus,
              "--inter", str(workers), "--intra", str(threads), "--out", str(directory),
              "--split", split, "--clients", str(clients), "--rounds", *map(str, rounds),
              "--beam", str(beam), "--lock", str(args.lock)]
    log = directory / f"ct2.b{beam}.w{workers}x{threads}.c{clients}.log"
    with log.open("w", encoding="utf8") as stream:
        subprocess.run(params, check=True, stdout=stream, stderr=subprocess.STDOUT)
    summaries = []
    for cycle in rounds:
        for pair in ["en-zh", "zh-en"]:
            filename = directory / f"ct2.{split}.{pair}.b{beam}.w{workers}x{threads}.c{clients}.r{cycle}.json"
            summary = json.loads(filename.read_bytes())["summary"]
            print(filename.name, summary["rate"], summary["busyCores"], summary["p95"], flush=True)
            summaries.append(summary)
    return sum(s["success"] for s in summaries) / sum(s["seconds"] for s in summaries)


def main(args):
    choices = {}
    for clients, layouts in [(8, [(4, 1), (2, 2), (1, 4)]), (1, [(1, 4), (1, 2), (1, 1)])]:
        scores = {layout: execute(args, "tune", *layout, clients, [0]) for layout in layouts}
        choices[clients] = max(scores, key=scores.get)
        print("Selected", clients, choices[clients], flush=True)
    choices[32] = choices[8]
    (args.out / "choices.json").write_text(json.dumps(choices, indent=2) + "\n", encoding="utf8")
    for clients in [8, 1, 32]:
        execute(args, "dev", *choices[clients], clients, [0, 1, 2])
    execute(args, "dev", *choices[8], 8, [0, 1, 2], beam=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "formal")
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--lock", type=Path, default=Path("G:/mt-lab/formal.lock"))
    main(parser.parse_args())
