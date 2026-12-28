"""Run F32 CT2 conversions of Marian, SMALL-100 and M2M100 with explicit language tags."""
import argparse
import json
import os
from pathlib import Path
import random
import time

import psutil
import sentencepiece as sp

from corpus import ROOT, SEED, digest
from ct2 import binary_identity, exclusive, read, run
from hf_cpu import FOLDERS, WEIGHTS


class Converted:
    def __init__(self, args):
        import ctranslate2 as ct

        self.family = args.model
        source = args.weights / FOLDERS[args.model]
        path = args.converted / f"{args.model}-{args.dtype}"
        receipt = json.loads((args.receipts / (path.name + ".json")).read_bytes())
        for name, sha in receipt["converted"].items():
            if digest(path / name) != sha:
                raise ValueError(f"Converted file changed: {name}")
        load_cpu = time.process_time()
        start = time.perf_counter()
        self.vocab = {token: i for i, token in enumerate(json.loads((path / "shared_vocabulary.json").read_bytes()))}
        if self.family == "marian":
            self.spm = sp.SentencePieceProcessor(model_file=str(source / "source.spm"))
            self.decoder = sp.SentencePieceProcessor(model_file=str(source / "target.spm"))
        else:
            self.spm = self.decoder = sp.SentencePieceProcessor(model_file=str(source / "sentencepiece.bpe.model"))
        self.engine = ct.Translator(str(path), device="cpu", compute_type=args.dtype,
                                    inter_threads=args.inter, intra_threads=args.intra)
        expected = "int8_float32" if args.dtype == "int8" else "float32"
        if (self.engine.compute_type != expected or self.engine.num_translators != args.inter
                or self.engine.device != "cpu"):
            raise ValueError("CT2 configuration mismatch")
        self.options = dict(beam_size=1, min_decoding_length=0, max_decoding_length=160,
                            max_input_length=0, sampling_topk=1, return_end_token=True)
        process = psutil.Process()
        self.meta = dict(family=args.model, engine="CTranslate2", ct2=ct.__version__, spm=sp.__version__,
                         computeType=self.engine.compute_type, workers=args.inter, intra=args.intra, beam=1,
                         options=self.options, source=receipt, loadMs=1000*(time.perf_counter()-start),
                         loadCpuMs=1000*(time.process_time()-load_cpu),
                         loaded=process.memory_info().rss, device=self.engine.device, **binary_identity(ct, process))

    def translate(self, row):
        start = time.perf_counter()
        source, target = row["source"], row["target"]
        prefix = None
        if self.family == "marian":
            if (source, target) != ("en", "zh"):
                raise ValueError("Marian direction")
            tag = ">>cmn_Hans<<"
        elif self.family == "small100":
            tag = f"__{target}__"
        else:
            tag = f"__{source}__"
            prefix = [[f"__{target}__"]]
        source_tokens = [tag, *self.spm.encode(row["text"], out_type=str), "</s>"]
        if len(source_tokens) > 512:
            raise ValueError("Source limit")
        before = time.perf_counter()
        tokens = self.engine.translate_batch([source_tokens], target_prefix=prefix, **self.options)[0].hypotheses[0]
        after = time.perf_counter()
        if prefix and tokens[:1] != prefix[0]:
            raise ValueError("Target language not forced")
        limit = len(tokens) >= 160 or not tokens or tokens[-1] != "</s>"
        content = [t for t in tokens if t not in ("<s>", "</s>", "<unk>", "<pad>") and not t.startswith("__")]
        text = self.decoder.decode(content)
        finished = time.perf_counter()
        return dict(sourceTokens=len(source_tokens), inputTokens=len(source_tokens), generated=len(tokens),
                    text=text, ids=[self.vocab[token] for token in tokens], limit=limit,
                    sourceIds=[self.vocab.get(token, self.vocab["<unk>"]) for token in source_tokens],
                    encodeMs=1000*(before-start), translateMs=1000*(after-before), decodeMs=1000*(finished-after))


def main(args):
    process = psutil.Process()
    cpus = list(map(int, args.cpus.split(",")))
    process.cpu_affinity(cpus)
    if sorted(process.cpu_affinity()) != sorted(cpus) or args.intra * args.inter > len(cpus):
        raise ValueError("Thread budget")
    os.environ.update(OMP_NUM_THREADS=str(args.intra), MKL_NUM_THREADS=str(args.intra),
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    args.out.mkdir(exist_ok=True, parents=True)
    engine = None
    for cycle in args.rounds:
        for pair in args.pairs:
            if args.model == "marian" and pair != "en-zh":
                continue
            source = args.data / f"{args.split}.{pair}.jsonl"
            rows = read(source)
            random.Random(SEED + cycle).shuffle(rows)
            rows = rows[:args.limit]
            warm = read(args.data / f"warmup.{pair}.jsonl")
            name = f"{args.model}.{args.dtype}.{args.split}.{pair}.{len(rows)}.w{args.inter}x{args.intra}.c{args.clients}.r{cycle}.json"
            save = args.out / name
            if save.exists():
                continue
            with exclusive(args.lock):
                if engine is None:
                    engine = Converted(args)
                first_cpu = time.process_time()
                start = time.perf_counter()
                first = engine.translate(warm[0])
                cold = 1000*(time.perf_counter()-start)
                first_cpu_ms = 1000*(time.process_time()-first_cpu)
                for example in warm[1:args.warm]:
                    engine.translate(example)
                report = run(engine, process, rows, args.clients, fifo=True)
            summary = report["summary"]
            summary.update(startupCpuMs=summary["loadCpuMs"]+first_cpu_ms,
                           first=first, firstMs=cold, input=source.name, inputSha256=digest(source),
                           affinity=sum(1 << c for c in cpus), round=cycle, seed=SEED+cycle)
            save.with_suffix(".tmp").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
            save.with_suffix(".tmp").replace(save)
            print(name, summary["success"], round(summary["rate"], 3), summary["busyCores"], flush=True)
            if args.lock:
                time.sleep(.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["marian", "small100", "m2m100"])
    parser.add_argument("--converted", type=Path, default=Path("G:/mt-lab/ref/converted"))
    parser.add_argument("--receipts", type=Path, default=ROOT / "conversion")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "converted")
    parser.add_argument("--cpus", default="12,13,14,15")
    parser.add_argument("--inter", type=int, default=4)
    parser.add_argument("--intra", type=int, default=1)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--rounds", type=int, nargs="+", default=[0])
    parser.add_argument("--pairs", nargs="+", default=["en-zh", "zh-en"])
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--split", default="business")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dtype", choices=["float32", "int8"], default="float32")
    main(parser.parse_args())
