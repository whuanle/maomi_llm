"""Run authored examples and one reserved, segmented FLORES document on each model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from batch import FAMILIES, HERE, LAB, WEIGHTS


def run(args):
    data = HERE.parent / "reference/data"
    out = HERE / "results/documents"
    out.mkdir(parents=True, exist_ok=True)
    for direction in args.directions:
        for model in args.models:
            target = out / f"{model}.{direction}.json"
            if target.exists():
                continue
            command = ["dotnet", args.driver, FAMILIES[model], WEIGHTS[model], "2", "1", data]
            env = dict(os.environ, DECODER_QUEUE="1", DECODER_DIRECTION=direction,
                       TRANSLATION_CPU_MASK=str(args.mask), DOTNET_TieredCompilation="0")
            claim = target.with_suffix(".pending")
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            try:
                if target.exists():
                    continue
                print(time.strftime("%H:%M:%S"), target.name, flush=True)
                raw = subprocess.check_output(list(map(str, command)), env=env)
                meta, report = map(json.loads, raw.splitlines())
                report["metadata"] = meta
                for key in ("business", "document"):
                    group = report[key]
                    if group:
                        print(key, group["complete"], group["count"], group["ms"], flush=True)
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                temp.replace(target)
            finally:
                claim.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, default=LAB / "decoder/cases/Decoder.dll")
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--directions", nargs="+", choices=("en-zh", "zh-en"), default=["en-zh", "zh-en"])
    parser.add_argument("--mask", type=int, default=786432)
    run(parser.parse_args())
