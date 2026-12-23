"""Check production Marian vocabulary grouping against the saved original devtest translation."""
from pathlib import Path
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "reference/data"
sys.path[:0] = [str(HERE.parent), str(DATA.parent)]
from corpus import SEED
from run import LAB, WEIGHTS
from score import audit

def validate(split, expected):
    corpus = DATA / f"{split}.en-zh.jsonl"
    baseline = HERE / f"quality/marian-f32.en-zh.{split}.base.json"
    result = HERE / f"quality/marian-f32.en-zh.{split}.batched.json"
    if not result.exists():
        rows = corpus.read_bytes().splitlines()
        random.Random(SEED).shuffle(rows)
        with tempfile.TemporaryDirectory(dir=result.parent) as folder:
            manifest = Path(folder) / corpus.name
            manifest.write_bytes(b"\n".join(rows) + b"\n")
            output = Path(folder) / result.name
            command = ["dotnet", LAB / "marian-batch/bin/Runner/release/Runner.dll", "marian",
                       WEIGHTS["marian-f32"], manifest, DATA / "warmup.en-zh.jsonl", output, 8, 8, 1280, 1, 2]
            subprocess.run(list(map(str, command)), check=True, env=dict(os.environ, DOTNET_TieredCompilation="0"))
            output.replace(result)
    report = audit(corpus, [baseline, result], 0)
    meta = json.loads(result.read_bytes())["summary"]
    if (meta["clients"], meta["workers"], meta["affinity"], meta["cores"], meta["remainingBudget"]) != (8, 8, 1280, 2, 0):
        raise ValueError("Unexpected resources or incomplete release.")
    if report["comparisons"][0]["matchingRows"] != expected or meta["success"] != expected:
        raise ValueError("Marian batched vocabulary changed generation or failed")
    (HERE / f"quality/marian-f32.en-zh.{split}.batched-audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print(f"{split}: {expected}/{expected} match the original translation, source counts, generated IDs and stop conditions")


if __name__ == "__main__":
    validate("business", 20)
    validate("devtest", 1012)
