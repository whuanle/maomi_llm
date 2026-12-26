"""Run the four IndexTranslate settings with mirrored order and identical per-seed inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
from audit import GOLD, WEIGHT_SHA, digest, manifest, require, summarize  # noqa: E402

ORDER = ("rolling", "pool", "exact", "compact")
SEEDS = (20261227, 20261228)
N = 17


def select(seed, folder=None):
    data = manifest("dev", 8, seed)
    warm = manifest("warmup", 3, seed)
    if folder:
        original = (folder / f"{seed}.dev.jsonl").read_bytes()
        ready = (folder / f"{seed}.warmup.jsonl").read_bytes()
        require((original, ready) == (data, warm), "original manifest mismatch")
        data, warm = original, ready
    return b"".join(data.splitlines(keepends=True)[:N]), warm


def main():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    cpus = psutil.Process().cpu_affinity()
    require(cpus == [12, 13, 14, 15], "Bind the parent to CPUs 12..15")
    with args.weights.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT_SHA, "weights")
    gold = {r["id"]: r["output"] for r in json.loads(GOLD.read_bytes())["results"]}
    assembly = args.driver.parent / "Maomi.LLM.Runtime.Translation.IndexTranslate.dll"
    config = dict(
        cpus=cpus,
        weight=WEIGHT_SHA,
        reference=digest(GOLD.read_bytes()),
        driver=digest(args.driver.read_bytes()),
        assembly=digest(assembly.read_bytes()),
        runs=[],
    )
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    args.folder.mkdir(parents=True, exist_ok=False)
    for i, seed in enumerate(SEEDS):
        data, warm = select(seed, args.inputs)
        cases = [json.loads(line) for line in data.splitlines()]
        path = args.folder / f"{seed}.dev.jsonl"
        path.write_bytes(data)
        pre = args.folder / f"{seed}.warmup.jsonl"
        pre.write_bytes(warm)
        for policy in ORDER if i == 0 else ORDER[::-1]:
            print(time.strftime("%H:%M:%S"), seed, policy, flush=True)
            cmd = ["dotnet", args.driver, args.weights, path, pre, policy, "8"]
            raw = subprocess.check_output(cmd, env=env, timeout=600).replace(
                b"\r\n", b"\n"
            )
            dest = args.folder / f"{seed}.{policy}.json"
            dest.write_bytes(raw)
            print(summarize(json.loads(raw), cases, gold, policy, 8), flush=True)
            config["runs"].append(
                dict(
                    file=dest.name,
                    manifest=digest(data),
                    warmup=digest(warm),
                    sha256=digest(raw),
                )
            )
            (args.folder / "config.json").write_text(
                json.dumps(config, indent=2) + "\n", "utf8"
            )


if __name__ == "__main__":
    main()
