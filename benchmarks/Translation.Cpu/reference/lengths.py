"""Record publisher-tokenizer lengths before and after each production-equivalent template."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import psutil

from corpus import PAIRS, QINGYI, ROOT, digest
from hf_cpu import ARTIFACTS, FOLDERS, RESEARCH, WEIGHTS, identify, module, prepare


def input_ids(args):
    import sentencepiece as sp

    if args.model == "qingyi":
        tokenizer = sp.SentencePieceProcessor(model_file=str(args.model_dir / "spm.model"))

        def qingyi(row):
            ids = tokenizer.encode(row["text"])
            return len(ids), [tokenizer.piece_to_id(f"<2{row['target']}>"), *ids, 3]
        return qingyi

    sys.path.insert(0, str(args.artifacts / "model-research/translation/venv/Lib/site-packages"))
    if args.model == "plamo":
        sys.path.insert(0, str(args.research / "plamo-dependencies-v1/runtime"))
    if args.model in ["hunyuan", "index"]:
        sys.path.insert(0, str(args.research / "modern-runtime"))
    import transformers as hf
    directory, _ = identify(args)
    client = None
    if args.model == "index":
        path = args.research / "index-client-source-v1/translate.py"
        if digest(path) != "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5":
            raise ValueError("Index prompt client changed")
        client = module(path)
    if args.model == "plamo":
        name = json.loads((directory / "tokenizer_config.json").read_bytes())["tokenizer_class"]
        cls = getattr(module(directory / "tokenization_plamo.py"), name)
    elif args.model == "small100":
        cls = module(directory / "tokenization_small100.py").SMALL100Tokenizer
    elif args.model == "marian":
        cls = hf.MarianTokenizer
    elif args.model == "m2m100":
        cls = hf.M2M100Tokenizer
    else:
        cls = hf.AutoTokenizer
    tokenizer = cls.from_pretrained(directory, local_files_only=True)

    def encode(row):
        inputs, _ = prepare(args.model, tokenizer, row, client)
        raw = tokenizer.encode(row["text"], add_special_tokens=False)
        return len(raw), inputs["input_ids"][0].tolist()
    return encode


def run(args):
    psutil.Process().cpu_affinity([16, 17] if args.acceptance else [12, 13, 14, 15])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      NUMBA_CACHE_DIR=str(args.cache), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    folder = args.out / "devtest" if args.acceptance else args.out
    folder.mkdir(parents=True, exist_ok=True)
    encode = input_ids(args)
    pairs = {"marian": ["en-zh"], "qingyi": ["en-zh", "zh-en"]}.get(args.model, PAIRS)
    lengths = defaultdict(list)
    if args.acceptance:
        pairs = [args.direction]
    split = "devtest" if args.acceptance else "dev"
    suffix = ".zh-en" if args.direction == "zh-en" else ""
    destination = folder / f"{args.model}{suffix}.jsonl"
    with destination.with_suffix(".tmp").open("w", encoding="utf8", newline="\n") as stream:
        for pair in pairs:
            rows = (args.data / f"{split}.{pair}.jsonl").read_text(encoding="utf8").splitlines()
            if args.acceptance and len(rows) != 1012:
                raise ValueError(f"Expected 1,012 {pair} devtest samples")
            for line in rows:
                row = json.loads(line)
                raw, ids = encode(row)
                checksum = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
                lengths[pair].append(len(ids))
                stream.write(json.dumps(dict(id=row["id"], raw=raw, input=len(ids),
                                              inputIdsSha256=checksum), separators=(",", ":")) + "\n")
    destination.with_suffix(".tmp").replace(destination)
    print(args.model, {k: (min(v), max(v)) for k, v in lengths.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", choices=[*FOLDERS, "qingyi"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "lengths")
    parser.add_argument("--acceptance", action="store_true", help="Generate devtest token IDs")
    parser.add_argument("--direction", choices=("en-zh", "zh-en"), help="Devtest direction, default en-zh")
    parser.add_argument("--research", type=Path, default=RESEARCH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--model-dir", type=Path, default=QINGYI)
    parser.add_argument("--cache", type=Path, default=Path("G:/mt-lab/ref/numba"))
    options = parser.parse_args()
    if options.direction and not options.acceptance:
        parser.error("--direction requires --acceptance")
    if options.direction == "zh-en" and options.model == "marian":
        parser.error("The Marian en-zh checkpoint only supports English to Chinese")
    options.direction = options.direction or "en-zh"
    if options.model:
        run(options)
    else:
        families = ["marian", "small100", "m2m100"] if options.acceptance else ["qingyi", *FOLDERS]
        if options.direction == "zh-en":
            families = [family for family in FOLDERS if family != "marian"]
        for family in families:
            subprocess.run([sys.executable, "-B", "-X", "utf8", __file__, family, *sys.argv[1:]], check=True)
