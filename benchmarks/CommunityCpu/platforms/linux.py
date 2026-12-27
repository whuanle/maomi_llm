"""Replay a staged lab on Linux x64. A new revision reuses only inputs and the reference software."""
import argparse
import base64
import csv
import json
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.sched_setaffinity(0, {0, 2, 4, 6})
os.environ.update(DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                  TOKENIZERS_PARALLELISM="false", PYTHONPATH=str(ROOT / "env"),
                  EMBED_LAB=str(ROOT), EMBED_MINI=str(ROOT))
sys.path.insert(0, str(ROOT / "embedding"))
from run import models

TRANSLATIONS = {
    "marian": ("marian-f32.gguf", "pool"),
    "small100": ("small100/model.safetensors", "default"),
    "m2m100": ("m2m100-418m/maomi-m2m100-f32/model.safetensors", "default"),
}


def setup():
    for wheel in sorted(Path("wheels").glob("*.whl")):
        with zipfile.ZipFile(wheel) as files:
            files.extractall("env")
    for app in ("embed/Embedding.Cpu", "mt/Runner", "vision/Maomi.LLM.VisionCpu"):
        (ROOT / "base" / app).chmod(0o700)
        target = ROOT / "candidate" / Path(app).parent
        if target.is_dir():
            for path in (ROOT / "base" / Path(app).parent).iterdir():
                if not (target / path.name).exists():
                    shutil.copy2(path, target / path.name)
            (ROOT / "candidate" / app).chmod(0o700)


def ort(model, turn, dest, workers=1, inputs=Path("queries")):
    from reference import Reference
    import numpy as np

    warm, data = [], []
    for line in (inputs / f"{model}-{turn}.tsv").read_text().splitlines():
        key, encoded = line.split("\t")
        sample = key, base64.b64decode(encoded).decode()
        (warm if key == "warm" else data).append(sample)
    now = time.perf_counter
    start = now()
    ref = Reference(model, "ort", 4 // workers)
    loaded = now()
    ref.infer([warm[0][1]])
    first = now()

    def one(item):
        key, text = item
        begin = now()
        vector, ids, trunc = ref.infer([text])
        end = now()
        row = [key, len(ids[0]), trunc[0], (begin-start_run)*1000, (end-start_run)*1000, vector.shape[1]]
        return row, vector[0]

    def measure_queries(dispatch):
        nonlocal start_run
        cpu = time.process_time()
        start_run = now()
        outputs = list(dispatch(one, data))
        return outputs, (now()-start_run)*1000, (time.process_time()-cpu)*1000

    start_run = first
    if workers == 1:
        for _, text in warm[1:]:
            ref.infer([text])
        outputs, ms, cpu_ms = measure_queries(map)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, warm))
            outputs, ms, cpu_ms = measure_queries(pool.map)
    rows, vectors = zip(*outputs)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with (dest / "time.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ms", "cpu", "peak", "loadMs", "first"])
        writer.writerow([ms, cpu_ms, peak, (loaded-start)*1000, (first-loaded)*1000])
    with (dest / "output.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "tokens", "truncated", "start", "end", "dim"])
        writer.writerows(rows)
    np.stack(vectors).astype("<f4").tofile(dest / "output.bin")


def run(task, revision, turn, dest, filtered_base=False, queries=1, inputs=Path("queries")):
    app = Path("base" if revision in ("ct2", "ort") else revision)
    if task in TRANSLATIONS:
        if revision == "ct2":
            command = [sys.executable, "-B", "translation/converted_batch.py", "--model", task,
                       "--split", "dev", "--config", 8, 1, 4, "--cycle", turn, "--out", dest,
                       "--weights", ROOT, "--converted", ROOT, "--lock", ROOT / "ct2.lock"]
        else:
            rows = Path("translation/data/dev.en-zh.jsonl").read_bytes().splitlines()
            random.Random(20261223 + turn).shuffle(rows)
            (dest / "input.jsonl").write_bytes(b"\n".join(rows)+b"\n")
            weights, layout = TRANSLATIONS[task]
            command = [app / "mt/Runner", task, ROOT / weights, dest / "input.jsonl",
                       "translation/data/warmup.en-zh.jsonl", dest / "results.json", 8, 8, 85, 1, 4, layout]
    elif task == "yolo":
        command = [app / "vision/Maomi.LLM.VisionCpu", "yolov8n", "coco", f"test{turn}.txt", dest,
                   "ort" if revision == "ort" else "managed", 4, 1, 100, .25, .45, "skia"]
    elif revision == "ort":
        command = [sys.executable, "-B", __file__, "--ort", task, turn, dest, "--queries", queries, "--inputs", inputs]
    else:
        command = [app / "embed/Embedding.Cpu", task, ROOT / "models" / task / "model.safetensors",
                   inputs / f"{task}-{turn}.tsv", queries, queries, dest / "output", "55", "packed"]
    env = os.environ.copy()
    if task in models:
        env["DOTNET_ReadyToRun"] = "0"
    with (dest / ("time.csv" if task in models and revision != "ort" else "run.log")).open("w") as log:
        subprocess.run(list(map(str, command)), check=True, env=env, stdout=log)
    if task in TRANSLATIONS and revision != "ct2":
        summary = json.loads((dest / "results.json").read_bytes())["summary"]
        if summary["adapter"] != ("BatchedAdapter" if revision == "base" and not filtered_base else "FilteredAdapter"):
            raise ValueError(summary["adapter"])


def measure(args):
    for task in args.tasks:
        reference = "ct2" if task in TRANSLATIONS else "ort"
        versions = ["base", reference]
        if args.candidate:
            versions.append(args.candidate)
        for turn in range(3):
            offset = turn % len(versions)
            order = versions[offset:] + versions[:offset]
            if args.reverse:
                order.reverse()
            for version in order:
                dest = Path(args.out) / task / f"{version}-{turn}"
                if (dest / "done").exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                print(task, version, turn, flush=True)
                run(task, version, turn, dest, args.filtered_base, args.queries, args.inputs)
                (dest / "done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--ort", nargs=3)
    parser.add_argument("--candidate")
    parser.add_argument("--reverse", action="store_true", help="Reverse the rotated order within each turn.")
    parser.add_argument("--queries", type=int, choices=(1, 4), default=1, help="Concurrent embedding requests")
    parser.add_argument("--filtered-base", action="store_true")
    parser.add_argument("--inputs", type=Path, default=Path("queries"), help="Directory of embedding TSVs.")
    parser.add_argument("--out", default="linux")
    parser.add_argument("--tasks", nargs="+", default=[*models[:6], "yolo", "marian"])
    args = parser.parse_args()
    if args.setup:
        setup()
    elif args.ort:
        ort(args.ort[0], int(args.ort[1]), Path(args.ort[2]), args.queries, args.inputs)
    else:
        measure(args)
