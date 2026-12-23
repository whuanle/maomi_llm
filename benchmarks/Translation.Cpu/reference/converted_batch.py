"""Eight closed-loop callers using native multi-row CT2 translation of the converted F32 weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from batch_ct2 import BatchQueue, run_batches
from converted_cpu import Converted, WEIGHTS
from corpus import ROOT, digest
from ct2 import clock, exclusive

OUTPUT = ROOT / "converted-batched"
FAMILIES = ["marian", "small100", "m2m100"]
CONFIGS = [(4, 2, 2), (4, 1, 4), (8, 1, 4)]


class ConvertedQueue(BatchQueue):
    def translate_many(self, batch):
        model = self.model
        directions = {(row["source"], row["target"]) for row, _, _ in batch}
        if len(directions) != 1:
            raise ValueError("Expected one direction per reference batch")
        source_lang, target_lang = directions.pop()
        if model.family == "marian" and (source_lang, target_lang) != ("en", "zh"):
            raise ValueError("Marian direction")
        target_tag = f"__{target_lang}__"
        tag = {"marian": ">>cmn_Hans<<", "m2m100": f"__{source_lang}__"}.get(model.family, target_tag)
        inputs = [[tag, *model.spm.encode(row["text"], out_type=str), "</s>"] for row, _, _ in batch]
        if any(len(tokens) > 512 for tokens in inputs):
            raise ValueError("Source token limit")
        prefix = [[target_tag] for _ in inputs] if model.family == "m2m100" else None
        before = clock()
        results = model.engine.translate_batch(inputs, target_prefix=prefix, **model.options)
        after = clock()
        outputs = []
        for source, result in zip(inputs, results, strict=True):
            tokens = result.hypotheses[0]
            if prefix and tokens[:1] != [target_tag]:
                raise ValueError("Missing forced target tag")
            limit = len(tokens) >= 160 or not tokens or tokens[-1] != "</s>"
            content = [t for t in tokens if t not in ("<s>", "</s>", "<unk>", "<pad>") and not t.startswith("__")]
            outputs.append(dict(text=model.decoder.decode(content), inputTokens=len(source), sourceTokens=len(source),
                                generated=len(tokens), limit=limit, ids=[model.vocab[t] for t in tokens],
                                sourceIds=[model.vocab.get(t, model.vocab["<unk>"]) for t in source]))
        return outputs, before, after


def report_path(folder, model, split, config, cycle):
    size, inter, intra = config
    count = 40 if split == "tune" else 100
    return folder / split / f"{model}.float32.{split}.en-zh.{count}.batch{size}.w{inter}x{intra}.c8.r{cycle}.json"


def measure(args):
    size, args.inter, args.intra = args.config
    proc = psutil.Process()
    proc.cpu_affinity(args.cpu_ids)
    if sorted(proc.cpu_affinity()) != sorted(args.cpu_ids):
        raise RuntimeError("Unexpected CPU affinity")
    os.environ.update(OMP_NUM_THREADS=str(args.intra), MKL_NUM_THREADS=str(args.intra),
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    engine = Converted(args)
    engine.meta.update(affinity=args.mask, cores=4)
    target = report_path(args.out, args.model, args.split, args.config, args.cycle)
    run_batches(engine, proc, ConvertedQueue, target, args.split, "en-zh", args.cycle, size, args.inter)


def launch(args, model, split, config, cycle):
    path = report_path(args.out, model, split, config, cycle)
    if not path.exists():
        cmd = [sys.executable, "-X", "utf8", "-B", __file__, "--model", model, "--split", split,
               "--cycle", cycle, "--config", *config, "--weights", args.weights,
               "--converted", args.converted, "--out", args.out, "--lock", args.lock, "--cpus", args.cpus]
        subprocess.run(list(map(str, cmd)), check=True)
        time.sleep(.5)
    meta = json.loads(path.read_bytes())["summary"]
    if meta["success"] != meta["count"] or meta["affinity"] != args.mask:
        raise ValueError("Incomplete or misplaced run: " + path.name)
    return dict(path=path.name, sha256=digest(path), config=config, rate=meta["rate"],
                p95=meta["p95"], peak=meta["peak"], success=meta["success"])


def series(args):
    selection = {}
    for i, family in enumerate(FAMILIES):
        order = CONFIGS[i:] + CONFIGS[:i]
        trials = [launch(args, family, "tune", config, 0) for config in order]
        winner = min(trials, key=lambda row: (-row["rate"], row["p95"]))
        selection[family] = dict(trials=trials, best=winner["config"])
        pending = args.out / "selection.tmp"
        with pending.open("w", encoding="utf8", newline="\n") as output:
            json.dump(selection, output, indent=2, ensure_ascii=False)
            output.write("\n")
        pending.replace(args.out / "selection.json")
        print(family, winner["config"], flush=True)
    for cycle in range(3):
        for family in FAMILIES[cycle:] + FAMILIES[:cycle]:
            launch(args, family, "dev", selection[family]["best"], cycle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--lock", type=Path, default=Path("G:/mt-lab/formal.lock"))
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--converted", type=Path, default=Path("G:/mt-lab/ref/converted"))
    parser.add_argument("--model", choices=FAMILIES)
    parser.add_argument("--split", choices=["dev", "tune"])
    parser.add_argument("--config", type=int, nargs=3)
    parser.add_argument("--cycle", type=int, default=0)
    parser.set_defaults(receipts=ROOT / "conversion", dtype="float32")
    args = parser.parse_args()
    args.cpu_ids = list(map(int, args.cpus.split(",")))
    if len(args.cpu_ids) != 4 or len(set(args.cpu_ids)) != 4 or min(args.cpu_ids) < 0:
        parser.error("Specify four different nonnegative CPU indices")
    args.mask = sum(1 << cpu for cpu in args.cpu_ids)
    if args.config:
        if tuple(args.config) not in CONFIGS or not args.model or not args.split:
            parser.error("Provide a configured model, layout and split")
        with exclusive(args.lock):
            if not report_path(args.out, args.model, args.split, args.config, args.cycle).exists():
                measure(args)
    else:
        series(args)
