"""Model qualification on spare CPUs. Do not use these concurrent runs for performance claims."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "quality"
DATA = HERE.parent / "reference" / "data"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(DATA.parent))
from run import WEIGHTS, LAB
from score import audit
from corpus import SEED

CASES = [
    ("business", "en-zh", ["marian-f16", "marian-f32", "marian-q8_0", "small100", "m2m100"]),
    ("business", "zh-en", ["small100", "m2m100"]),
    ("devtest", "en-zh", ["marian-f16"]),
    ("devtest", "zh-en", ["small100", "m2m100"]),
    ("dev", "zh-en", ["small100", "m2m100"]),
    ("dev", "fr-en", ["small100", "m2m100"]),
    ("devtest", "en-zh", ["marian-q8_0", "marian-f32", "small100", "m2m100"]),
]


def generate(version, mask, model, corpus, direction, target):
    if target.exists():
        return
    workers = 4 if corpus.name == "devtest.zh-en.jsonl" else 2
    # The output is published only after the runner has finished every input.
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        lines = corpus.read_text(encoding="utf8").splitlines()
        random.Random(SEED).shuffle(lines)
        shuffled = Path(temp) / corpus.name
        shuffled.write_text("\n".join(lines) + "\n", encoding="utf8")
        result = Path(temp) / target.name
        runner = LAB / version / "bin/Runner/release/Runner.dll"
        command = ["dotnet", runner, model.split("-")[0], WEIGHTS[model], shuffled,
                   DATA / f"warmup.{direction}.jsonl", result, 8, workers, mask, 1, workers]
        print("Running", target.name, flush=True)
        subprocess.run(list(map(str, command)), env=dict(os.environ, DOTNET_TieredCompilation="0"), check=True)
        result.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["base", "check"])
    parser.add_argument("--mask", type=int)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.run and not args.mask:
        parser.error("Select a CPU affinity mask for each version.")
    args.out.mkdir(parents=True, exist_ok=True)
    for split, direction, models in CASES:
        corpus = DATA / f"{split}.{direction}.jsonl"
        for model in models:
            stem = f"{model}.{direction}.{split}"
            if args.case and stem not in args.case:
                continue
            if args.run and not args.case and split == "devtest" and direction == "zh-en":
                # This series has its own four-core affinity and four sessions.
                continue
            reports = {v: args.out / f"{stem}.{v}.json" for v in ("base", "check")}
            if args.run:
                generate(args.run, args.mask, model, corpus, direction, reports[args.run])
                continue
            if not all(p.exists() for p in reports.values()):
                print("Pending", stem)
                continue
            scores = audit(corpus, list(reports.values()), 0)
            (args.out / f"{stem}.audit.json").write_text(
                json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
            before, after = scores["scores"]
            comparison = scores["comparisons"][0]
            print(stem, after["success"], after["count"], round(after["bleu"], 3),
                  round(after["chrf"], 3), comparison["matchingRows"], comparison["differences"])
            if comparison["matchingRows"] != before["count"]:
                raise ValueError(f"Translation regression for {stem}")


if __name__ == "__main__":
    main()
