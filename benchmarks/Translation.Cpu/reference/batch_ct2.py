"""QingYi true multi-row CT2 calls from eight concurrent, closed-loop callers."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

import psutil

from corpus import QINGYI, ROOT, SEED, digest
from ct2 import QingYi, binary_identity, clock, exclusive, read, run, verified_hashes

OUTPUT = ROOT / "batched"
PAIRS = ("en-zh", "zh-en")
LAYOUTS = [(4, 1), (2, 2), (1, 4)]
CONFIGS = [(1, 4, 1)] + [(size, *layout) for size in (2, 4, 8) for layout in LAYOUTS]


class BatchQueue:
    def __init__(self, model, pool, size, count):
        self.model = model
        self.pool = pool
        self.size = size
        self.remaining = count
        self.lock = threading.Lock()
        self.waiting = []
        self.calls = []
        # All eight clients may submit. The worker pool caps simultaneous CT2 calls.
        self.meta = dict(model.meta, workers=8, batchSize=size)

    def translate(self, row):
        arrival = clock()
        future = Future()
        with self.lock:
            self.waiting.append((row, arrival, future))
            self.remaining -= 1
            if len(self.waiting) == self.size or self.remaining == 0:
                batch = self.waiting
                self.waiting = []
                number = len(self.calls)
                self.calls.append([item["id"] for item, _, _ in batch])
                self.pool.submit(self.execute, number, batch)
        return future.result()

    def translate_many(self, batch):
        inputs = [[f"<2{item['target']}>", *self.model.spm.encode(item["text"], out_type=str)]
                  for item, _, _ in batch]
        if any(len(tokens) + 1 > 512 for tokens in inputs):
            raise ValueError("Source token limit")
        before = clock()
        translations = self.model.engine.translate_batch(inputs, **self.model.config)
        after = clock()
        outputs = []
        for tokens, result in zip(inputs, translations, strict=True):
            target = result.hypotheses[0]
            eos = bool(target and target[-1] == "</s>")
            content = target[:-1] if eos else target
            outputs.append(dict(text=self.model.spm.decode(content).strip(),
                                inputTokens=len(tokens)+1, sourceTokens=len(tokens)+1,
                                generated=len(content), limit=not eos,
                                sourceIds=[self.model.vocabulary[t] for t in tokens] + [3],
                                ids=[self.model.vocabulary[t] for t in content]))
        return outputs, before, after

    def execute(self, number, batch):
        start = clock()
        try:
            outputs, before, after = self.translate_many(batch)
            done = clock()
        except Exception as error:
            for _, _, future in batch:
                future.set_exception(error)
            return
        for (_, arrival, future), output in zip(batch, outputs):
            output.update(batch=number, batchQueueMs=1000*(start-arrival),
                          batchEncodeMs=1000*(before-start), batchTranslateMs=1000*(after-before),
                          batchDecodeMs=1000*(done-after))
            future.set_result(output)


def filename(split, pair, config, cycle, output=OUTPUT):
    size, inter, intra = config
    return output / split / f"{pair}.batch{size}.w{inter}x{intra}.r{cycle}.json"


def measure(args):
    size, inter, intra = args.config
    process = psutil.Process()
    cpus = list(map(int, args.cpus.split(",")))
    process.cpu_affinity(cpus)
    if set(process.cpu_affinity()) != set(cpus) or inter * intra > len(set(cpus)):
        raise RuntimeError("CPU affinity")
    os.environ.update(OMP_NUM_THREADS=str(intra), MKL_NUM_THREADS=str(intra),
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    import ctranslate2 as ct

    hashes = verified_hashes(args.model)
    start = clock()
    engine = QingYi(args, inter, intra)
    engine.meta.update(loadMs=1000*(clock()-start), affinity=sum(1 << cpu for cpu in cpus), hashes=hashes,
                       loaded=process.memory_info().rss, **binary_identity(ct, process))
    for pair in args.pairs:
        path = filename(args.split, pair, args.config, args.cycle, args.out)
        if path.exists():
            continue
        run_batches(engine, process, BatchQueue, path, args.split, pair, args.cycle, size, inter)


def run_batches(engine, process, queue_type, path, split, pair, cycle, size, inter):
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus = ROOT / "data" / f"{split}.{pair}.jsonl"
    warmup = read(ROOT / "data" / f"warmup.{pair}.jsonl")
    rows = read(corpus)
    random.Random(SEED + cycle).shuffle(rows)
    with ThreadPoolExecutor(max_workers=inter) as pool:
        warm = run(queue_type(engine, pool, size, len(warmup)), process, warmup, 8, fifo=True)
        if warm["summary"]["success"] != len(warmup):
            raise ValueError("Batch warmup failed")
        queue = queue_type(engine, pool, size, len(rows))
        report = run(queue, process, rows, 8, fifo=True)
    for row in report["results"]:
        if row["output"]:
            row["queueMs"] += row["output"].pop("batchQueueMs")
    meta = report["summary"]
    first_batch = [row for row in warm["results"] if row["output"]["batch"] == 0]
    meta.update(input=corpus.name, inputSha256=digest(corpus), workers=inter,
                round=cycle, seed=SEED+cycle, calls=queue.calls,
                warmupSeconds=warm["summary"]["seconds"], warmupSuccess=warm["summary"]["success"],
                firstMs=max(row["ms"] for row in first_batch), firstBatchSize=len(first_batch))
    path.with_suffix(".tmp").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    path.with_suffix(".tmp").replace(path)
    print(split, path.name, meta["success"], round(meta["rate"], 3), round(meta["p95"], 1), flush=True)


def series(args):
    def launch(split, config, cycle):
        if all(filename(split, pair, config, cycle, args.out).exists() for pair in PAIRS):
            return
        subprocess.run([sys.executable, "-X", "utf8", "-B", __file__, "--split", split, "--model", str(args.model),
                        "--cpus", args.cpus, "--out", str(args.out),
                        "--config", *map(str, config), "--cycle", str(cycle)], check=True)

    with exclusive(args.lock):
        for config in CONFIGS:
            launch("tune", config, 0)
    options = []
    for config in CONFIGS:
        trials = [json.loads(filename("tune", pair, config, 0, args.out).read_bytes())["summary"] for pair in PAIRS]
        options.append(dict(config=config, success=sum(s["success"] for s in trials),
                            rate=sum(s["success"] for s in trials)/sum(s["seconds"] for s in trials),
                            maxP95=max(s["p95"] for s in trials)))
    eligible = [row for row in options if row["success"] == 80 and row["config"][0] > 1]
    best = max(eligible, key=lambda row: (row["rate"], -row["maxP95"]))
    selection = dict(candidates=options, bestBatch=best, bestOverall=max([options[0], best], key=lambda x: x["rate"]))
    (args.out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf8")
    time.sleep(.5)
    with exclusive(args.lock):
        for cycle in range(3):
            order = [CONFIGS[0], best["config"]]
            for config in (order if cycle % 2 == 0 else reversed(order)):
                launch("dev", config, cycle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, default=Path("G:/mt-lab/formal.lock"))
    parser.add_argument("--model", type=Path, default=QINGYI)
    parser.add_argument("--config", type=int, nargs=3)
    parser.add_argument("--split", choices=["tune", "dev", "devtest"])
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, default=PAIRS)
    parser.add_argument("--cycle", type=int, default=0)
    parser.set_defaults(beam=2)
    args = parser.parse_args()
    if args.config:
        diagnostic = args.split in ("dev", "devtest") and args.config == [8, 1, 2]
        if (tuple(args.config) not in CONFIGS and not diagnostic) or not args.split:
            parser.error("Unsupported batch layout or missing split")
        measure(args)
    else:
        series(args)
