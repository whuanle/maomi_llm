"""Compare native and CPU Transformers scores before applying an identical fixed continuation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
# Keep the adjacent profile.py out of torch's stdlib cProfile imports.
sys.path = [str(HERE.parent / "reference"), *(p for p in sys.path if Path(p).resolve() != HERE)]
import hf_cpu
import psutil

FAMILIES = {"plamo": "Plamo", "hunyuan": "Hunyuan", "index": "IndexTranslate"}


def environment(args):
    psutil.Process().cpu_affinity(args.cpus)
    threads = len(args.cpus)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                      NUMBA_NUM_THREADS=str(threads), NUMBA_CACHE_DIR=str(args.cache))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.artifacts / "model-research/translation/venv/Lib/site-packages"))
    runtime = "plamo-dependencies-v1/runtime" if args.model == "plamo" else "modern-runtime"
    sys.path.insert(0, str(args.research / runtime))
    import transformers
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    return torch, transformers


def differences(native, upstream):
    import numpy as np

    if native.shape != upstream.shape or not np.isfinite(native).all() or not np.isfinite(upstream).all():
        raise ValueError("Nonfinite values or vocabulary mismatch.")
    error = np.abs(native.astype(np.float64) - upstream)
    worst = int(error.argmax())

    def describe(vector):
        order = np.argsort(-vector, kind="stable")[:5]
        return dict(sha256=hashlib.sha256(vector).hexdigest(), top5=order.tolist(),
                    top5Scores=vector[order].tolist(), worstValue=float(vector[worst]))

    return dict(vocabulary=int(native.size), maxAbs=float(error[worst]), meanAbs=float(error.mean()),
                medianAbs=float(np.median(error)), worstId=worst, native=describe(native), upstream=describe(upstream))


def compare_cache(cache, captures, request, step):
    import numpy as np

    summary = {}
    full_count = linear_count = 0
    for layer, state in enumerate(cache.layers):
        if getattr(state, "keys", None) is not None:
            index = full_count
            full_count += 1
            tensors = {"keys": state.keys.transpose(1, 2), "values": state.values.transpose(1, 2)}
        else:
            index = linear_count
            linear_count += 1
            tensors = {"conv": state.conv_states, "recurrent": state.recurrent_states}
        for kind, tensor in tensors.items():
            path = captures / f"{request}.{step}.{kind}.{index}.f32"
            native = np.fromfile(path, dtype="<f4")
            upstream = tensor.float().contiguous().view(-1).numpy()
            if native.shape != upstream.shape:
                raise ValueError(f"Cache size mismatch for {path}: {native.shape} vs {upstream.shape}")
            delta = np.abs(native - upstream)
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite cache value.")
            worst = int(delta.argmax())
            summary.setdefault(kind, []).append(dict(layer=layer, elements=int(delta.size), worstIndex=worst,
                                                      maxAbs=float(delta[worst]), meanAbs=float(delta.mean(dtype=np.float64)),
                                                      nativeValue=float(native[worst]), upstreamValue=float(upstream[worst])))
    if (full_count, linear_count) != {"Plamo": (16, 0), "Hunyuan": (32, 0), "IndexTranslate": (6, 18)}[captures.name]:
        raise ValueError("Missing cache layer.")
    return summary


def measure(model, tokenizer, client, args, sample, prefix, captures, request):
    import torch

    inputs, params = hf_cpu.prepare(args.model, tokenizer, sample, client)
    prompt = inputs["input_ids"][0].tolist()
    params["max_new_tokens"] = 3
    raw, processed, cached, times, states = [], [], [], [], []

    def start(module, inputs):
        times.append(time.perf_counter())

    def observe(module, inputs, output):
        times[-1] = 1000 * (time.perf_counter() - times[-1])
        raw.append(output.logits[0, -1].float().clone().numpy())
        cached.append(int(output.past_key_values.get_seq_length()))
        states.append(compare_cache(output.past_key_values, captures, request, len(raw)))

    def force(input_ids, scores):
        index = len(processed)
        if input_ids[0].tolist() != prompt + prefix[:index]:
            raise ValueError("Upstream did not use the requested prefix.")
        processed.append(scores[0].float().clone().numpy())
        if index == len(prefix):
            return scores
        replacement = torch.full_like(scores, -torch.inf)
        replacement[0, prefix[index]] = 0
        return replacement

    with model.register_forward_pre_hook(start), model.register_forward_hook(observe):
        model.generate(**inputs, **params, logits_processor=[force])
    if len(raw) != 3 or len(processed) != 3:
        raise ValueError("Unexpected early stop.")
    return prompt, raw, processed, cached, times, states


def main(args):
    torch, transformers = environment(args)
    import numpy as np

    family = FAMILIES[args.model]
    directory, identity = hf_cpu.identify(args)
    client = None
    if args.model == "index":
        script = args.research / "index-client-source-v1/translate.py"
        if hf_cpu.digest(script) != "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5":
            raise ValueError("Index prompt client mismatch.")
        client = hf_cpu.module(script)
    model, tokenizer = hf_cpu.load(args, directory, transformers, torch)
    captures = args.native / family
    metadata, *requests = map(json.loads, (args.native / (family + ".jsonl")).read_bytes().splitlines())
    if int(metadata["mask"]) != sum(1 << c for c in args.cpus) or metadata["permits"] != len(args.cpus):
        raise ValueError("Native and reference CPU assignments differ.")
    selected = {}
    with (captures / "selected.csv").open() as rows:
        for row in csv.reader(rows):
            request, step, chosen, cached = map(int, row)
            selected[request, step] = chosen, cached
    archived = {}
    with (RESULTS / "profile-v1" / (family + ".csv")).open() as rows:
        for row in csv.DictReader(rows):
            archived[int(row["request"]), int(row["step"])] = row["logitSha256"].lower()
    with (args.native / (family + ".csv")).open() as rows:
        native_times = {(int(r["request"]), int(r["step"])): float(r["ms"])
                        for r in csv.DictReader(rows) if r["stage"] == "forward"}
    prefixes = [list(map(int, line.split(","))) for line in (captures / "prefixes.csv").read_text().splitlines()]
    corpus = HERE.parent / "reference/data/tune.en-zh.jsonl"
    sources = {r["text"]: r for r in map(json.loads, corpus.read_bytes().splitlines())}
    sources["Good morning."] = dict(id="warmup", text="Good morning.", source="en", target="zh")
    rows = []
    for request, (run, prefix) in enumerate(zip(requests, prefixes, strict=True), 1):
        sample = sources[run["sources"][0]]
        output = run["outputs"][0]
        with torch.inference_mode():
            prompt, raw, scores, cache, timings, states = measure(model, tokenizer, client, args, sample, prefix,
                                                                 captures, request)
        if prompt + prefix != output["Ids"][:-1] or len(prompt) != output["Prompt"]:
            raise ValueError("Native and upstream prompt or fixed IDs differ.")
        for index in range(3):
            step = index + 1
            chosen, cached = selected[request, step]
            if cached != cache[index] or cached != len(prompt) + index:
                raise ValueError(f"Cache cursor mismatch: {cached}, {cache[index]}, {len(prompt) + index}.")
            row = dict(id=sample["id"], request=request, step=step, prompt=prompt, prefix=prefix[:index],
                       nativeCache=cached, upstreamCache=cache[index], nativeForwardMs=native_times[request, step],
                       upstreamForwardMs=timings[index], nativeSelected=chosen, cacheComparisons=states[index])
            for kind, reference in (("raw", raw[index]), ("scores", scores[index])):
                native = np.fromfile(captures / f"{request}.{step}.{kind}.f32", dtype="<f4")
                row[kind] = differences(native, reference)
            if row["raw"]["native"]["sha256"] != archived[request, step]:
                raise ValueError("Fixed-prefix native logits changed from original native baseline.")
            if row["scores"]["native"]["top5"][0] != chosen:
                raise ValueError("Native selection mismatch.")
            row["selectedMatch"] = row["scores"]["upstream"]["top5"][0] == chosen
            print(args.model, request, step, row["raw"]["maxAbs"], row["selectedMatch"], flush=True)
            rows.append(row)
    if len(rows) != 9:
        raise ValueError("Missing request or step.")
    report = dict(**identity, native=metadata, torch=torch.__version__, transformers=transformers.__version__,
                  modelClass=type(model).__name__, tokenizerClass=type(tokenizer).__name__, dtype=str(model.dtype),
                  threads=torch.get_num_threads(), cpus=psutil.Process().cpu_affinity(), results=rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / (args.model + ".json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FAMILIES)
    parser.add_argument("native", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "fixed-prefix")
    parser.add_argument("--cpus", type=int, nargs="+", default=[18, 19])
    parser.add_argument("--artifacts", type=Path, default=hf_cpu.ARTIFACTS)
    parser.add_argument("--weights", type=Path, default=hf_cpu.WEIGHTS)
    parser.add_argument("--research", type=Path, default=hf_cpu.RESEARCH)
    parser.add_argument("--cache", type=Path, default=Path("G:/mt-lab/ref/numba"))
    main(parser.parse_args())
