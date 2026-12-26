"""Run independent IndexTranslate processes. The parent must bind to CPUs 16..19."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import psutil
from audit import GOLD, WEIGHT_SHA, digest, manifest, summarize, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--per-band", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--clients", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if args.rounds < 1 or args.per_band * 5 < args.clients:
        parser.error("Invalid client or round count")
    cpus = psutil.Process().cpu_affinity()
    if len(cpus) != 4:
        parser.error("Bind the parent process to four CPUs")
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Unexpected checkpoint")
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    gold = {
        r["id"]: r["output"]
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    config = dict(
        rounds=args.rounds,
        seed=args.seed,
        clients=args.clients,
        perBand=args.per_band,
        cpus=cpus,
        reference=digest(GOLD.read_bytes()),
        weight=WEIGHT_SHA,
        driver=digest(args.driver.read_bytes()),
        assembly=digest(
            (
                args.driver.parent / "Maomi.LLM.Runtime.Translation.IndexTranslate.dll"
            ).read_bytes()
        ),
        runs=[],
    )
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    for n in range(args.rounds):
        seed = args.seed + n
        data = manifest("dev", args.per_band, seed)
        cases = [json.loads(line) for line in data.splitlines()]
        warm = folder / f"{seed}.warmup.jsonl"
        warm.write_bytes(manifest("warmup", 3, seed))
        path = folder / f"{seed}.dev.jsonl"
        path.write_bytes(data)
        for policy in ("fifo", "rolling") if n % 2 == 0 else ("rolling", "fifo"):
            print(time.strftime("%H:%M:%S"), seed, policy, flush=True)
            raw = subprocess.check_output(
                [
                    "dotnet",
                    args.driver,
                    args.weights,
                    path,
                    warm,
                    policy,
                    str(args.clients),
                ],
                env=env,
                timeout=1800,
            )
            raw = raw.replace(b"\r\n", b"\n")
            dest = folder / f"{seed}.{policy}.json"
            dest.write_bytes(raw)
            summary = summarize(json.loads(raw), cases, gold, policy, args.clients)
            print(summary, flush=True)
            config["runs"].append(
                dict(
                    file=dest.name,
                    seed=seed,
                    policy=policy,
                    manifest=digest(data),
                    sha256=digest(raw),
                )
            )
            (folder / "config.json").write_text(
                json.dumps(config, indent=2) + "\n", "utf8"
            )
    validate(folder)


if __name__ == "__main__":
    main()
