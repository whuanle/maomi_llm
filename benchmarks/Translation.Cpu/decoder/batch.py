"""Closed-loop FIFO with up to three ready requests per submission."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from batch_result import normalize
from run import LAB, WEIGHTS, exclusive

FAMILIES = {"plamo": "Plamo", "hunyuan": "Hunyuan", "index": "IndexTranslate"}


def quality_report(folder, filename):
    local = HERE / "results" / folder / filename
    if folder == "reverse-acceptance" and not local.exists():
        return HERE.parent / "linux" / folder / filename
    return local


def run(args, clients, cycle):
    data = HERE.parent / "reference/data"
    if args.acceptance_mask is not None:
        mask, folder, split, direction = args.acceptance_mask, "acceptance", "devtest", "en-zh"
    elif args.reverse_acceptance_mask is not None:
        mask, folder, split, direction = args.reverse_acceptance_mask, "reverse-acceptance", "devtest", "zh-en"
    elif args.reverse_mask is not None:
        mask, folder, split, direction = args.reverse_mask, "reverse", "dev", "zh-en"
    else:
        mask, folder, split, direction = 85, "batch", "dev", "en-zh"
    diagnostic = folder != "batch"
    if mask < 1 or (diagnostic and (mask & 85 or args.limit or cycle or clients != 8)):
        raise ValueError("Use independent cores and the entire split for quality diagnostics.")
    out = HERE / "results" / folder
    out.mkdir(parents=True, exist_ok=True)
    corpus = data / f"{split}.{direction}.jsonl"
    samples = corpus.read_text(encoding="utf-8").splitlines()
    random.Random(20261223 + cycle).shuffle(samples)
    if args.limit:
        samples = samples[:args.limit]
    with tempfile.TemporaryDirectory(dir=LAB) as tmp:
        manifest = Path(tmp) / "requests.jsonl"
        manifest.write_text("\n".join(samples) + "\n", encoding="utf-8")
        env = dict(os.environ, DECODER_QUEUE="1", DECODER_DIRECTION=direction, DOTNET_TieredCompilation="0",
                   TRANSLATION_CPU_MASK=str(mask), DECODER_WARMUP_FILE=str(data / f"warmup.{direction}.jsonl"))
        env["DECODER_CLIENTS"] = str(clients)
        suffix = f".r{cycle}" if cycle else ""
        for model in (args.models[::-1] if cycle % 2 else args.models):
            target = out / f"{model}.{direction}.{split}{len(samples)}.c{clients}.batch3{suffix}.json"
            if target.exists():
                continue
            family = FAMILIES[model]
            command = ["dotnet", args.driver, family, WEIGHTS[model], str(mask.bit_count()), "1", manifest]
            if diagnostic:
                stem = f"{model}.zh-en" if direction == "zh-en" else model
                if folder == "reverse-acceptance":
                    stem += ".devtest"
                env["DECODER_CHECKPOINT"] = str(LAB / "decoder" / f"{stem}.progress.jsonl")
            with nullcontext() if diagnostic else exclusive():
                print(time.strftime("%H:%M:%S"), target.name, flush=True)
                raw = subprocess.check_output(list(map(str, command)), env=env)
            report = normalize(raw, clients, cycle, args.driver, family, manifest, samples)
            summary = report["summary"]
            print(summary, flush=True)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            temp.replace(target)
            if diagnostic:
                subprocess.run([sys.executable, "-X", "utf8", str(HERE.parent / "reference/score.py"),
                                str(corpus), str(target), "--round", "0", "--out", str(out / f"{model}.audit.json")],
                               check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, default=LAB / "decoder/queue/Decoder.dll")
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--limit", type=int)
    quality = parser.add_mutually_exclusive_group()
    quality.add_argument("--acceptance-mask", type=int, help="Run English to Chinese devtest on spare cores.")
    quality.add_argument("--reverse-mask", type=int, help="Run Chinese to English dev100 on spare cores.")
    quality.add_argument("--reverse-acceptance-mask", type=int, help="Run Chinese to English devtest on spare cores.")
    parser.add_argument("--clients", type=int, nargs="+", default=[8])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    for cycle in range(args.start, args.start + args.rounds):
        for clients in args.clients:
            run(args, clients, cycle)
