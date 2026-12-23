"""Check Chinese-to-English prompt IDs and rescore the native decoder reports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from corpus import ROOT, SEED, digest
from hf_cpu import FOLDERS, RESEARCH, WEIGHTS
from score import index_report, score
from summarize import manifest, verify_tokenizer, write


MODELS = {"plamo": ("Plamo", {1, 16}), "hunyuan": ("Hunyuan", {120020}),
          "index": ("IndexTranslate", {248044, 248046})}
INDEX_TOKENIZER = WEIGHTS / FOLDERS["index"] / "tokenizer.json"


def check_trimmed_sources(samples, rows, expected, tokenizer_path):
    # Index's client strips outer whitespace before applying its translation prompt.
    sys.path.insert(0, str(RESEARCH / "modern-runtime"))
    try:
        import tokenizers
    finally:
        sys.path.pop(0)

    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    trimmed = {}
    for identifier, sample in samples.items():
        text = sample["text"]
        if text == text.strip() or rows[identifier]["output"] is None:
            continue
        raw = tokenizer.encode(text, add_special_tokens=False).ids
        stripped = tokenizer.encode(text.strip(), add_special_tokens=False).ids
        if len(raw) != expected[identifier]["raw"]:
            raise ValueError("Publisher raw source length mismatch: " + identifier)
        prompt = rows[identifier]["output"]["sourceIds"]
        offset = next((i for i in range(len(prompt)) if prompt[i:i + len(stripped)] == stripped), None)
        if offset is None:
            raise ValueError("Stripped source missing from Index prompt: " + identifier)
        trimmed[identifier] = dict(raw=len(raw), stripped=len(stripped), input=len(prompt), offset=offset,
                                   rawIds=raw, strippedIds=stripped)
    return dict(tokenizerSha256=digest(tokenizer_path), tokenizers=tokenizers.__version__, trimmed=trimmed)


def audit(family, split, index_tokenizer=INDEX_TOKENIZER):
    corpus = ROOT / f"data/{split}.zh-en.jsonl"
    samples = manifest(corpus)
    holdout = split == "devtest"
    if len(samples) != (1012 if holdout else 100):
        raise ValueError("Incomplete corpus")
    linux = holdout and family != "plamo"
    root = ROOT.parent / ("linux" if linux else "decoder/results")
    folder = root / ("reverse-acceptance" if holdout else "reverse")
    path = folder / f"{family}.zh-en.{split}{len(samples)}.c8.batch3.json"
    meta = json.loads(path.read_bytes())["summary"]
    model, end_ids = MODELS[family]
    if (meta["clients"], meta["family"], meta["cycle"]) != (8, model, 0):
        raise ValueError("Unexpected native settings in " + path.name)
    lines = corpus.read_bytes().splitlines()
    random.Random(SEED).shuffle(lines)
    signatures = {hashlib.sha256(ending.join(lines) + ending).hexdigest() for ending in (b"\n", b"\r\n")}
    if meta["manifest"] not in signatures:
        raise ValueError("Shuffled input digest mismatch in " + path.name)
    rows = index_report(path, samples, 0)
    directory = ROOT / "lengths/devtest" if holdout else ROOT / "lengths"
    stem = f"{family}.zh-en" if holdout else family
    lengths = directory / f"{stem}.jsonl"
    expected = manifest(lengths)
    if holdout and list(expected) != list(samples):
        raise ValueError("Publisher tokenizer output is incomplete or reordered")
    verify_tokenizer(stem, rows, directory)
    source_check = check_trimmed_sources(samples, rows, expected, index_tokenizer) if family == "index" else None
    missing = []
    stops = Counter()
    batches = Counter(row["batch"] for row in rows.values())
    if len(batches) != meta["batches"] or max(batches.values()) > 3:
        raise ValueError("Native microbatch count mismatch in " + path.name)
    for identifier, row in rows.items():
        if row["size"] != batches[row["batch"]]:
            raise ValueError("Native microbatch size mismatch in " + identifier)
        output = row["output"]
        if not output:
            missing.append(identifier)
            continue
        ids = output["ids"]
        source_length = expected[identifier]["raw"]
        if source_check and identifier in source_check["trimmed"]:
            source_length = source_check["trimmed"][identifier]["stripped"]
        if len(output["sourceIds"]) != output["inputTokens"] or output["sourceTokens"] != source_length:
            raise ValueError("Incorrect raw or templated source length in " + identifier)
        if (len(ids) != output["generated"] or not 0 < len(ids) <= 160 or ids[-1] not in end_ids or
                end_ids.intersection(ids[:-1]) or output["limit"] != (row["status"] == "limit")):
            raise ValueError("Invalid generation or stop condition in " + identifier)
        stops[ids[-1]] += 1
    quality = score(path, rows, samples, "en")
    result = dict(corpus=corpus.name, corpusSha256=digest(corpus), shuffledSha256=meta["manifest"],
                  native=path.relative_to(ROOT.parent).as_posix(), assembly=meta["assembly"],
                  mask=meta["metadata"]["mask"], prompts=lengths.relative_to(ROOT).as_posix(),
                  promptsSha256=digest(lengths), matchedPrompts=len(rows)-len(missing), missingPrompts=missing,
                  batches=len(batches), endTokens=stops, quality=quality)
    if source_check:
        result["indexSourceLengths"] = source_check
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--split", choices=("dev", "devtest"), default="devtest")
    parser.add_argument("--index-tokenizer", type=Path, default=INDEX_TOKENIZER)
    args = parser.parse_args()
    for family in args.models:
        result = audit(family, args.split, args.index_tokenizer)
        if args.split == "devtest":
            write(ROOT / f"audit/reverse.devtest.{family}.json", result)
        quality = result["quality"]
        print(family, result["matchedPrompts"], quality["status"], quality["bleu"], quality["chrf"])
