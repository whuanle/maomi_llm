"""Four-core, CPU-only Transformers translation using the publisher's original checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time


def configure(args):
    work = args.work.resolve()
    folder = work / "hf"
    cache = folder / "cache" / args.model
    cache.mkdir(exist_ok=True, parents=True)
    os.sched_setaffinity(0, range(4))
    if os.sched_getaffinity(0) != set(range(4)):
        raise RuntimeError("Expected CPUs 0 to 3")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", NUMBA_NUM_THREADS="4",
                      NUMBA_CACHE_DIR=str(cache), HF_HOME=str(cache), TORCH_HOME=str(cache),
                      XDG_CACHE_HOME=str(cache), TMPDIR=str(cache), OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    variant = "plamo" if args.model == "plamo" else "modern"
    sys.path[:0] = [str(folder), str(folder / "lib" / variant), str(folder / "lib/main")]
    return work


def run(args, work):
    import psutil
    import torch
    import transformers
    from batch_ct2 import BatchQueue
    from corpus import SEED, digest
    from ct2 import clock, read, run as closed_loop
    from hf_cpu import identify, load, measure, module, prepare

    process = psutil.Process()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    args.weights = work / "models"
    directory, identity = identify(args)
    client = None
    if args.model == "index":
        script = work / "hf/index-client-source-v1/translate.py"
        if digest(script) != "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5":
            raise ValueError("Unexpected Index prompt client")
        client = module(script)
    before = clock()
    model, tokenizer = load(args, directory, transformers, torch)
    elapsed = clock() - before
    generation = model.generation_config
    stop = generation.eos_token_id
    eos = set(stop if isinstance(stop, list) else [stop])
    pad = generation.pad_token_id
    if pad is None or model.config.is_encoder_decoder or torch.version.cuda is not None:
        raise ValueError("Expected the specified CPU decoder and padding token")
    folder = work / "hf-results"
    folder.mkdir(exist_ok=True)
    smoke = args.split == "business"
    source = work / "data" / f"{args.split}.en-zh.jsonl"
    rows = read(source)
    random.Random(SEED).shuffle(rows)
    if smoke:
        rows = rows[:2]
    warm = read(work / "data/warmup.en-zh.jsonl")
    if len(warm) != 10 or len(rows) != (2 if smoke else 100):
        raise ValueError("Unexpected corpus count")
    if {row["text"] for row in warm} & {row["text"] for row in rows}:
        raise ValueError("Warmup overlap")
    size = 2 if smoke else 8
    target = folder / f"{args.model}.{args.split}.en-zh.{len(rows)}.batch{size}.json"
    params = prepare(args.model, tokenizer, warm[0], client)[1]
    identity.update(family=args.model, engine="Transformers", torch=str(torch.__version__),
                    transformers=transformers.__version__, modelClass=type(model).__name__,
                    tokenizerClass=type(tokenizer).__name__, intra=torch.get_num_threads(),
                    interop=torch.get_num_interop_threads(), dtype=str(model.dtype), device=str(model.device),
                    affinity=sum(1 << cpu for cpu in process.cpu_affinity()), cores=4,
                    loadMs=1000*elapsed, loaded=process.memory_info().rss, options=params,
                    eos=sorted(eos), pad=pad, input=source.name, inputSha256=digest(source),
                    round=0, seed=SEED, wheelManifest=digest(work / "hf/hf-linux-wheels.json"))

    class PublisherBatch(BatchQueue):
        @torch.inference_mode()
        def translate_many(self, batch):
            sources = []
            raw_lengths = []
            for row, _, _ in batch:
                inputs, options = prepare(args.model, tokenizer, row, client)
                ids = inputs["input_ids"][0].tolist()
                if options != params or not 0 < len(ids) <= 512:
                    raise ValueError("Unexpected template or options")
                sources.append(ids)
                raw_lengths.append(len(tokenizer.encode(row["text"], add_special_tokens=False)))
            width = max(map(len, sources))
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(sources):
                ids[i, -len(seq):] = torch.tensor(seq, dtype=torch.long)
                mask[i, -len(seq):] = 1
            before = clock()
            output = model.generate(input_ids=ids, attention_mask=mask, **params)
            after = clock()
            results = []
            for i, generated in enumerate(output[:, width:].tolist()):
                end = next((j + 1 for j, token in enumerate(generated) if token in eos), len(generated))
                if any(token != pad for token in generated[end:]):
                    raise ValueError("Unexpected token after EOS")
                tokens = generated[:end]
                limit = len(tokens) >= 160 or not tokens or tokens[-1] not in eos
                text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                results.append(dict(text=text, sourceIds=sources[i], inputTokens=len(sources[i]),
                                    sourceTokens=raw_lengths[i], generated=len(tokens), ids=tokens, limit=limit))
            return results, before, after

    def translate(pool, items):
        queue = PublisherBatch(argparse.Namespace(meta=identity), pool, size, len(items))
        report = closed_loop(queue, process, items, 8, fifo=True)
        for row in report["results"]:
            if not row["output"]:
                raise RuntimeError(f"{row['id']}: {row['status']}")
            row["queueMs"] += row["output"].pop("batchQueueMs")
        report["summary"].update(calls=queue.calls, workers=1)
        return report

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool:
        if smoke:
            originals = [measure(model, tokenizer, args, row, client) for row in rows]
            report = translate(pool, rows)
            report["single"] = originals
            report["identical"] = all(
                a["status"] == b["status"] == "ok" and
                all(a["output"][k] == b["output"][k] for k in ("sourceIds", "ids", "limit", "text"))
                for a, b in zip(originals, report["results"], strict=True))
        else:
            check = json.loads((folder / f"{args.model}.business.en-zh.2.batch2.json").read_bytes())
            if not check["identical"] or check["summary"]["modelSha256"] != identity["modelSha256"]:
                raise ValueError("First verify two held-out business examples")
            warmup = translate(pool, warm)
            if warmup["summary"]["success"] != len(warm):
                raise ValueError("Incomplete warmup")
            print(args.model, "warmup", warmup["summary"]["seconds"], flush=True)
            report = translate(pool, rows)
            report["summary"].update(warmupSuccess=len(warm), warmupSeconds=warmup["summary"]["seconds"],
                                     firstMs=max(item["ms"] for item in warmup["results"][:size]))
    target.with_suffix(".tmp").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    target.with_suffix(".tmp").replace(target)
    print(target.name, report["summary"]["success"], report["summary"]["seconds"], flush=True)
    if smoke and not report["identical"]:
        raise ValueError("Single and batched results differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("model", choices=["plamo", "hunyuan", "index"])
    parser.add_argument("--split", choices=["business", "dev"], default="business")
    options = parser.parse_args()
    directory = configure(options)
    from ct2 import exclusive
    with exclusive(directory / "formal.lock"):
        run(options, directory)
