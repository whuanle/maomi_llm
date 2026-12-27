"""Replay the same FLORES rows with eight clients per model, including queue time."""
import json
import random
from pathlib import Path

import psutil

from matrix import ASSETS, BENCH, CPUS, LAB, MODELS, rotate, run

REF = BENCH / "Translation.Cpu/reference"
PYTHON = Path("G:/mt-lab/ref/venv/Scripts/python.exe")
WEIGHTS = {
    "qingyi": ASSETS / "mt-small-test-1215/more/qingyi/model.bin",
    "marian": MODELS / "opus-mt-en-zh/gguf/maomi-marian-en-zh-f32.gguf",
    "small100": MODELS / "small100/model.safetensors",
    "m2m100": MODELS / "m2m100-418m/maomi-m2m100-f32/model.safetensors",
}


def measure(family, pair, turn):
    rows = (REF / f"data/dev.{pair}.jsonl").read_bytes().splitlines()
    random.Random(20261223 + turn).shuffle(rows)
    source = LAB / f"dev-{pair}-{turn}.jsonl"
    source.write_bytes(b"\n".join(rows) + b"\n")
    for engine in rotate(["maomi", "ct2"], turn):
        dest = LAB / "translation" / f"{family}-{pair}" / f"{engine}-{turn}"
        if engine == "maomi":
            qingyi = family == "qingyi"
            run(dest, ["dotnet", LAB / "mt/Runner.dll", family, WEIGHTS[family], source,
                       REF / f"data/warmup.{pair}.jsonl", dest / "results.json", 8, 4 if qingyi else 8,
                       85, 2 if qingyi else 1, 4, "shared" if qingyi else "default"])
        else:
            if family == "qingyi":
                args = [REF / "batch_ct2.py", "--pairs", pair, "--model", WEIGHTS[family].parent]
            else:
                args = [REF / "converted_batch.py", "--model", family, "--weights", MODELS]
            run(dest, [PYTHON, "-X", "utf8", "-B", *args, "--split", "dev", "--config", 8, 1, 4,
                       "--cycle", turn, "--out", dest, "--cpus", "0,2,4,6"])
        report, = [p for p in dest.rglob("*.json") if p.name != "command.json"]
        results = json.loads(report.read_bytes())
        if [r["id"] for r in results["results"]] != [json.loads(r)["id"] for r in rows]:
            raise ValueError("FLORES input mismatch")
        print(family, pair, engine, results["summary"]["rate"], flush=True)


if __name__ == "__main__":
    psutil.Process().cpu_affinity(CPUS)
    for model in WEIGHTS:
        for direction in (["en-zh", "zh-en"] if model == "qingyi" else ["en-zh"]):
            for cycle in range(3):
                measure(model, direction, cycle)
