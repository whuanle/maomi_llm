"""Run the same 100 shuffled requests on Linux. Stage the files as described in README.md."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import strftime

from batch_result import normalize
from ct2 import exclusive
from hf_cpu import FOLDERS

ROOT = Path(__file__).resolve().parent
FAMILIES = {"plamo": "Plamo", "hunyuan": "Hunyuan", "index": "IndexTranslate"}
MODELS = ["marian-f32", "marian-f16", "marian-q8_0", "small100", "m2m100", *FAMILIES]


def weight(model):
    family = model.split("-")[0]
    root = Path("models") / FOLDERS[family]
    if family == "marian":
        return root / f"gguf/maomi-marian-en-zh-{model[7:]}.gguf"
    if family == "m2m100":
        root /= "maomi-m2m100-f32"
    return root / "model.safetensors"


def reference(family, cycle, out, split, inter):
    intra = 4 // inter
    subprocess.run([sys.executable, "-B", "converted_cpu.py", family, "--weights", "models",
                    "--converted", "converted", "--pairs", "en-zh", "--split", split,
                    "--cpus", "0,1,2,3", "--rounds", str(cycle), "--out", out, "--clients", "8",
                    "--inter", str(inter), "--intra", str(intra)], check=True)
    path = next(out.glob(f"{family}.float32.{split}.en-zh.*.w{inter}x{intra}.c8.r{cycle}.json"))
    return json.loads(path.read_bytes())["summary"]


def run(model, cycle, allow_reference, clients, workers, marian_batch=False, decoder_partitions=False):
    out = Path("out/light" if workers == 4 else "out/partition")
    if marian_batch:
        out = Path("out/marian-batched")
        workers = 8
    out.mkdir(exist_ok=True, parents=True)
    samples = Path("data/dev.en-zh.jsonl").read_bytes().splitlines()
    random.Random(20261223 + cycle).shuffle(samples)
    manifest = Path("light.jsonl")
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    family = model.split("-")[0]
    group = ["base", "release"]
    if marian_batch:
        group = ["base", "marian-batch"] if clients == 8 else ["marian-batch"]
    workers = min(clients, workers)
    if decoder_partitions:
        out = Path("out/partition")
        out.mkdir(exist_ok=True, parents=True)
        group = ["release"]
    elif model in FAMILIES:
        group.append("batch3")
        workers = 1
    elif allow_reference and model in ("marian-f32", "small100", "m2m100"):
        group.append("ct2")
        rates = {}
        for inter in (1, 2, 4):
            stats = reference(family, 0, Path("out/light-tune"), "tune", inter)
            assert stats["success"] == 40
            rates[inter] = stats["rate"]
        inter = max(rates, key=rates.get)
    offset = cycle % len(group)
    for build in group[offset:] + group[:offset]:
        if build == "ct2":
            reference(family, cycle, out, "dev", inter)
            continue
        name = f"{model}.en-zh.dev100.b2.c{clients}.w{workers}.r{cycle}.{build}.json"
        path = out / name
        if path.exists():
            continue
        temp = path.with_suffix(".tmp")
        if build == "batch3":
            driver = Path("batch/Decoder")
            env = dict(os.environ, DECODER_QUEUE="1", DECODER_CLIENTS=str(clients), DECODER_DIRECTION="en-zh",
                       DECODER_WARMUP_FILE="data/warmup.en-zh.jsonl", TRANSLATION_CPU_MASK="15")
            raw = subprocess.check_output([driver, FAMILIES[model], weight(model), "4", "1", manifest], env=env)
            report = normalize(raw, clients, cycle, driver, FAMILIES[model], manifest, samples)
            temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
        else:
            subprocess.run([f"./{build}/Runner", family, weight(model), manifest, "data/warmup.en-zh.jsonl",
                            temp, str(clients), str(workers), "15", "2", "4"], check=True, stdout=subprocess.DEVNULL)
        summary = json.loads(temp.read_bytes())["summary"]
        temp.replace(path)
        print(strftime("%H:%M:%S"), name, summary["success"], summary["rate"], summary["p95"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--clients", type=int, nargs="+", default=[8])
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--marian-batch", action="store_true", help="Run the optional Marian F32 vocabulary batcher")
    parser.add_argument("--decoder-partitions", action="store_true", help="Run decoder sessions on separate CPU partitions")
    args = parser.parse_args()
    if args.decoder_partitions:
        if args.marian_batch or args.workers not in (2, 4) or args.clients != [8]:
            parser.error("Use 2 or 4 workers and 8 clients for the decoder comparison.")
        args.models = list(FAMILIES)
        args.native_only = True
    if args.marian_batch:
        args.native_only = True
        args.models = ["marian-f32"]
    if not args.native_only and (args.clients != [8] or args.workers != 4):
        parser.error("Use --native-only for load sweeps beyond the tuned 8-client layout.")
    os.chdir(ROOT)
    os.sched_setaffinity(0, {0, 1, 2, 3})
    os.environ["DOTNET_TieredCompilation"] = "0"
    for cycle in range(args.rounds):
        for model in args.models:
            for clients in args.clients:
                with exclusive(Path("formal.lock")):
                    run(model, cycle, not args.native_only, clients, args.workers, args.marian_batch, args.decoder_partitions)
