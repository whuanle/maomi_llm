"""Paired closed-loop native CPU benchmark. Run from the repository root."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("MT_LAB", "G:/mt-lab"))
MODELS = Path(os.environ.get("MT_MODELS", "G:/models/maomi-bench"))
ASSETS = Path(os.environ.get("MT_ASSETS", "F:/workspace/maomi_llm/artifacts"))
WEIGHTS = {
    "qingyi": ASSETS / "mt-small-test-1215/more/qingyi/model.bin",
    "small100": MODELS / "small100/model.safetensors",
    "m2m100": MODELS / "m2m100-418m/maomi-m2m100-f32/model.safetensors",
    "plamo": MODELS / "plamo-3-translate-0.8b/model.safetensors",
    "index": MODELS / "index-translate-2b/model.safetensors",
    "hunyuan": MODELS / "hy-mt3-1.8b/model.safetensors",
}
for layout in ("f32", "f16", "q8_0"):
    WEIGHTS["marian-" + layout] = MODELS / f"opus-mt-en-zh/gguf/maomi-marian-en-zh-{layout}.gguf"
for model, directory in (("plamo", "Plamo"), ("index", "IndexTranslate"), ("hunyuan", "Hunyuan")):
    for layout in ("q4_k_m", "q4_k", "q8_0"):
        folder = ASSETS / "mt-mixed-1214" / directory
        if model == "hunyuan" and layout != "q4_k_m":
            folder = ASSETS / "hy-gguf-1214"
        WEIGHTS[f"{model}-{layout}"] = folder / (layout + ".gguf")


@contextlib.contextmanager
def exclusive():
    lock = LAB / "formal.lock"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.25)
    try:
        yield
    finally:
        lock.rmdir()
        time.sleep(0.5)


def run(args):
    out = HERE / args.output
    out.mkdir(parents=True, exist_ok=True)
    data = HERE / "reference/data"
    for direction in args.directions:
        warmup = data / f"warmup.{direction}.jsonl"
        for index in range(args.start, args.start + args.rounds):
            rows = (data / f"{args.split}.{direction}.jsonl").read_text(encoding="utf8").splitlines()
            random.Random(20261223 + index).shuffle(rows)
            selected = rows[:args.limit] if args.limit else rows
            manifest = LAB / f"{args.split}-{direction}-{len(selected)}-{index}-{os.getpid()}.jsonl"
            manifest.write_text("\n".join(selected) + "\n", encoding="utf8")
            for model in args.models:
                family = model.split("-")[0]
                if family == "marian" and direction != "en-zh":
                    continue
                for clients in args.clients:
                    workers = min(clients, args.workers)
                    for version in (args.versions if index % 2 == 0 else args.versions[::-1]):
                        filename = f"{model}.{direction}.{args.split}{len(selected)}.b{args.beam}.c{clients}.w{workers}.r{index}.{version}.json"
                        target = out / filename
                        if target.exists():
                            continue
                        runner = LAB / version / "bin/Runner/release/Runner.dll"
                        command = ["dotnet", runner, family, WEIGHTS[model], manifest, warmup,
                                   target.with_suffix(".tmp"), clients, workers, args.mask, args.beam, args.cores]
                        with exclusive():
                            print(time.strftime("%H:%M:%S"), filename, flush=True)
                            proc = subprocess.run(list(map(str, command)), env=dict(os.environ, DOTNET_TieredCompilation="0"))
                            if proc.returncode not in (0, 2) or not target.with_suffix(".tmp").exists():
                                raise RuntimeError(command)
                            target.with_suffix(".tmp").replace(target)
            manifest.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--versions", nargs="+", default=["base", "opt"])
    p.add_argument("--models", choices=WEIGHTS, nargs="+", default=["qingyi"])
    p.add_argument("--directions", nargs="+", default=["en-zh"])
    p.add_argument("--clients", type=int, nargs="+", default=[8])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mask", type=int, default=85)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--beam", type=int, default=2)
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", default="results")
    run(p.parse_args())
