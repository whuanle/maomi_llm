"""Offline, CPU-only Transformers generation from the pinned publisher checkpoints."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

import psutil

ROOT = Path(__file__).parent
ARTIFACTS = Path("F:/workspace/maomi_llm/artifacts")
RESEARCH = ARTIFACTS / "marian-inference-migration/20261209-01a25999/community-native/research"
WEIGHTS = Path("G:/models/maomi-bench")
FOLDERS = {"marian": "opus-mt-en-zh", "small100": "small100", "m2m100": "m2m100-418m",
           "plamo": "plamo-3-translate-0.8b", "hunyuan": "hy-mt3-1.8b", "index": "index-translate-2b"}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identify(args):
    model = args.model
    directory = args.weights / FOLDERS[model]
    if model == "marian":
        info = json.loads((args.artifacts / "model-research/translation/asset-manifest.json").read_bytes())
        files = {Path(row["path"]).name: row["sha256"] for row in info["files"]}
        repo, filename = info["repository"], "pytorch_model.bin"
    else:
        catalog = args.weights / "translation-community-20261209.lock.json"
        if digest(catalog) != "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631":
            raise ValueError("Publisher lock changed")
        info = next(row for row in json.loads(catalog.read_bytes())["models"] if row["id"] == directory.name)
        files = {row["file"]: row["sha256"] for row in info["files"]}
        repo, filename = info["repo"], info["weightFile"]
    for name, expected in files.items():
        if digest(directory / name) != expected:
            raise ValueError("Publisher hash mismatch: " + name)
    return directory, dict(repo=repo, revision=info["revision"], verifiedFiles=len(files),
                           modelSha256=files[filename])


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def load(args, directory, hf, torch):
    config = dict(local_files_only=True, attn_implementation="eager", output_loading_info=True)
    if args.model in ["marian", "small100", "m2m100"]:
        model_class = hf.MarianMTModel if args.model == "marian" else hf.M2M100ForConditionalGeneration
        tokenizer_class = {"marian": hf.MarianTokenizer, "m2m100": hf.M2M100Tokenizer}.get(args.model)
        if args.model == "small100":
            tokenizer_class = module(directory / "tokenization_small100.py").SMALL100Tokenizer
        tokenizer = tokenizer_class.from_pretrained(directory, local_files_only=True)
        config["torch_dtype"] = torch.float32
    elif args.model == "plamo":
        modeling = module(directory / "modeling_plamo.py")
        tokenizer_class = json.loads((directory / "tokenizer_config.json").read_bytes())["tokenizer_class"]
        tokenizer = getattr(module(directory / "tokenization_plamo.py"), tokenizer_class).from_pretrained(
            directory, local_files_only=True)
        config["config"] = modeling.Plamo3Config.from_pretrained(directory, local_files_only=True)
        config["dtype"] = torch.float32
        model_class = modeling.Plamo3ForCausalLM
    else:
        tokenizer = hf.AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        config["dtype"] = torch.float32
        model_class = hf.HunYuanDenseV1ForCausalLM if args.model == "hunyuan" else hf.Qwen3_5ForConditionalGeneration
    model, info = model_class.from_pretrained(directory, **config)
    if any(info.values()):
        raise ValueError(str(info))
    model.eval()
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Unexpected parameter dtype or device")
    return model, tokenizer


def prepare(model, tokenizer, row, client):
    text, src, tgt = row["text"], row["source"], row["target"]
    params = dict(num_beams=1, do_sample=False, use_cache=True, max_new_tokens=160)
    if model == "marian":
        if (src, tgt) != ("en", "zh"):
            raise ValueError("Marian direction")
        params.update(bad_words_ids=[[65000]], forced_eos_token_id=0, renormalize_logits=False)
        inputs = tokenizer(">>cmn_Hans<< " + text, return_tensors="pt")
    elif model in ["small100", "m2m100"]:
        params.update(forced_eos_token_id=2, early_stopping=False)
        if model == "small100":
            tokenizer.tgt_lang = tgt
        else:
            tokenizer.src_lang = src
            params["forced_bos_token_id"] = tokenizer.get_lang_id(tgt)
        inputs = tokenizer(text, return_tensors="pt")
    elif model == "plamo":
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], source_lang="zh-hans" if src == "zh" else src,
            target_lang="zh-hans" if tgt == "zh" else tgt, add_generation_prompt=True,
            tokenize=True, return_tensors="pt", return_dict=True)
    else:
        if model == "index":
            instruction = client.trans_prompt(text, tgt, src)
        else:
            language = {"zh": "Chinese", "en": "English", "fr": "French", "ja": "Japanese"}[tgt]
            instruction = (f"Translate the following text into {language}. Note that you should only output "
                           "the translated result without any additional explanation:\n\n" + text)
            params.update(repetition_penalty=1.05, top_k=50, temperature=1.0, top_p=1.0)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    return inputs, params


def measure(model, tokenizer, args, row, client):
    start = time.perf_counter()
    inputs, params = prepare(args.model, tokenizer, row, client)
    source_ids = inputs["input_ids"][0].tolist()
    if len(source_ids) > 512:
        raise ValueError("Formatted input exceeds 512 tokens")
    prompt = len(source_ids) if not model.config.is_encoder_decoder else 1
    encoded = time.perf_counter()
    output = model.generate(**inputs, **params)
    generated = time.perf_counter()
    ids = output[0, prompt:].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    finished = time.perf_counter()
    stop = model.generation_config.eos_token_id
    eos = stop if isinstance(stop, list) else [stop]
    limit = len(ids) == 160 or not ids or ids[-1] not in eos
    return dict(id=row["id"], group=row["group"], source=row["source"], target=row["target"],
                chars=len(row["text"]), queueMs=0, ms=1000*(finished-start), options=params,
                status="limit" if limit else "ok" if text.strip() else "empty",
                output=dict(text=text, generated=len(ids), limit=limit, ids=ids, sourceIds=source_ids,
                            inputTokens=len(source_ids), sourceTokens=len(source_ids) if prompt == 1 else
                            len(tokenizer.encode(row["text"], add_special_tokens=False)),
                            encodeMs=1000*(encoded-start), translateMs=1000*(generated-encoded),
                            decodeMs=1000*(finished-generated)))


def main(args):
    process = psutil.Process()
    process.cpu_affinity(list(map(int, args.cpus.split(","))))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      NUMBA_NUM_THREADS=str(args.threads), NUMBA_CACHE_DIR=str(args.cache))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.artifacts / "model-research/translation/venv/Lib/site-packages"))
    if args.model == "plamo":
        sys.path.insert(0, str(args.research / "plamo-dependencies-v1/runtime"))
    if args.model in ["index", "hunyuan"]:
        sys.path.insert(0, str(args.research / "modern-runtime"))
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    directory, identity = identify(args)
    client = None
    if args.model == "index":
        script = args.research / "index-client-source-v1/translate.py"
        if digest(script) != "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5":
            raise ValueError("Unexpected Index prompt client")
        client = module(script)
    start = time.perf_counter()
    model, tokenizer = load(args, directory, transformers, torch)
    load_ms = 1000*(time.perf_counter()-start)
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for pair in args.pairs:
            filename = args.data / f"{args.split}.{pair}.jsonl"
            rows = [json.loads(s) for s in filename.read_text(encoding="utf8").splitlines()]
            random.Random(20261223 + args.round).shuffle(rows)
            rows = rows[:args.limit]
            warm = json.loads((args.data / f"warmup.{pair}.jsonl").read_text(encoding="utf8").splitlines()[0])
            first = measure(model, tokenizer, args, warm, client)
            before = time.process_time()
            start = time.perf_counter()
            results = []
            for row in rows:
                result = measure(model, tokenizer, args, row, client)
                results.append(result)
                print(args.model, result["id"], result["status"], round(result["ms"], 2),
                      result["output"]["text"][:70], flush=True)
            seconds = time.perf_counter() - start
            cpu_ms = 1000*(time.process_time() - before)
            success = sum(r["status"] == "ok" for r in results)
            meta = dict(**identity, family=args.model, engine="Transformers", torch=torch.__version__,
                        transformers=transformers.__version__, modelClass=type(model).__name__,
                        tokenizerClass=type(tokenizer).__name__, threads=torch.get_num_threads(),
                        dtype=str(model.dtype), cpus=process.cpu_affinity(), count=len(results), success=success,
                        seconds=seconds, cpuMs=cpu_ms, rate=success/seconds, busyCores=cpu_ms/1000/seconds,
                        loadMs=load_ms, first=first, peak=process.memory_info().peak_wset, inputSha256=digest(filename))
            output = args.out / f"{args.model}.{args.split}.{pair}.{len(results)}.r{args.round}.json"
            output.write_text(json.dumps(dict(summary=meta, results=results), ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=FOLDERS)
    parser.add_argument("--cpus", default="12,13,14,15")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "upstream")
    parser.add_argument("--research", type=Path, default=RESEARCH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--cache", type=Path, default=Path("G:/mt-lab/ref/numba"))
    parser.add_argument("--pairs", nargs="+", default=["en-zh"])
    parser.add_argument("--split", default="business")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--round", type=int, default=0)
    main(parser.parse_args())
