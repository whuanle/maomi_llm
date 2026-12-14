"""Independent CPU reference evaluation. Never a Maomi production backend.

Run one model per fresh process; imports, load, first request and warm requests
have separate timing. Predictions and errors are preserved, including truncation.
"""
import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from download import read_json, write_json, verify, safe_path
from metrics import decision_scores, ocr_scores, percentiles

ROOT = Path(__file__).resolve().parents[2]


class MemorySampler:
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak_rss = self.peak_private = 0
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            info = self.process.memory_info()
            self.peak_rss = max(self.peak_rss, info.rss, getattr(info, "peak_wset", 0))
            self.peak_private = max(self.peak_private, getattr(info, "private", 0))
            self.stop.wait(.02)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def translation_backend(spec, folder, threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    torch.set_num_threads(threads)
    kind = spec["reference"]
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, src_lang="eng_Latn")
    cls = AutoModelForCausalLM if kind == "hunyuan" else AutoModelForSeq2SeqLM
    # F32 for all CPU reference models. Quantized GGUF is a separate experiment.
    model = cls.from_pretrained(str(folder), local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager").eval()

    @torch.inference_mode()
    def infer(row):
        source = row["source"]
        if kind == "hunyuan":
            text = "将以下文本翻译为简体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n" + source
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt")
            if not torch.is_tensor(tokens):
                tokens = tokens["input_ids"]
            kwargs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
        else:
            kwargs = tokenizer((">>cmn_Hans<< " if kind == "marian" else "") + source, return_tensors="pt", truncation=False)
        count = kwargs["input_ids"].shape[1]
        if count > 512:
            raise ValueError("Input exceeds common 512-token reference bound; no silent truncation")
        extra = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids("zho_Hans")} if kind == "nllb" else {}
        output = model.generate(**kwargs, do_sample=False, num_beams=1, max_new_tokens=160, use_cache=True, **extra)[0]
        generated = output[count:] if kind == "hunyuan" else output[1:]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        return {"text": tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "inputTokens": count, "outputTokens": len(generated), "hitOutputLimit": len(generated) >= 160,
                "endedWithEos": bool(len(generated) and int(generated[-1]) in eos)}
    return infer, {"backend": "transformers/PyTorch", "dtype": "float32", "device": "cpu", "attention": "eager", "maxInputTokens": 512,
                   "maxNewTokens": 160, "numBeams": 1, "doSample": False, "note": "Deterministic greedy comparison; differs from HY's recommended sampling. Marian source prefix cmn_Hans; NLLB eng_Latn->zho_Hans."}


def ocr_backend(spec, folder, root, threads):
    if spec["reference"].startswith("paddle"):
        from paddleocr import PaddleOCR
        pipeline = PaddleOCR(text_detection_model_dir=str(root / "pp-ocrv6-small-det"), text_recognition_model_dir=str(root / "pp-ocrv6-small-rec"),
                             text_detection_model_name="PP-OCRv6_small_det", text_recognition_model_name="PP-OCRv6_small_rec",
                             use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, device="cpu", cpu_threads=threads,
                             enable_mkldnn=False)

        def infer(row):
            result = next(iter(pipeline.predict(str(row["imagePath"]))))
            data = result.json
            if isinstance(data, str):
                data = json.loads(data)
            data = data.get("res", data)
            return {"text": "\n".join(data.get("rec_texts", [])), "raw": data, "hitOutputLimit": False}
        return infer, {"backend": "PaddleOCR/PaddlePaddle", "dtype": "float32", "device": "cpu", "mkldnn": False, "scope": "complete det+rec pipeline, orientation/unwarping disabled"}
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from PIL import Image
    torch.set_num_threads(threads)
    processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(str(folder), local_files_only=True, dtype=torch.float32, attn_implementation="sdpa").eval()
    prompt = {"granite_docling": "<doclang> [<ocr>]", "glm_ocr": "Text Recognition:", "lightonocr": ""}[spec["reference"]]

    @torch.inference_mode()
    def infer(row):
        image = Image.open(row["imagePath"]).convert("RGB")
        content = [{"type": "image", "image": image}]
        if prompt:
            content.append({"type": "text", "text": prompt})
        inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt", enable_thinking=False)
        fine_route = False
        if spec["reference"] == "granite_docling":
            fine_route = bool(model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0])
            if fine_route:
                inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                                      return_dict=True, return_tensors="pt", processor_kwargs={"fine_route": True})
        output = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True)[0]
        generated = output[inputs["input_ids"].shape[1]:]
        return {"text": processor.decode(generated, skip_special_tokens=True), "fineRoute": fine_route, "outputTokens": len(generated), "inputTokens": inputs["input_ids"].shape[1],
                "hitOutputLimit": len(generated) >= 512}
    return infer, {"backend": "transformers/PyTorch", "dtype": "float32", "device": "cpu", "attention": "sdpa", "prompt": prompt,
                   "maxNewTokens": 512, "doSample": False, "scope": "plain text task; skip special tokens; raw CER and common non-whitespace CER both retained"}


def decision_backend(spec, folder, threads):
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, str(ROOT / "artifacts/community-reference/source/JevEmbed/src"))
    from jevembed import JevEmbed, ModelConfig
    from jevembed.backends.sentence_transformers import SentenceTransformersBackend
    config = ModelConfig.load(folder / "jevembed.yaml")
    config = replace(config, model_name_or_path=str(folder), local_files_only=True, device="cpu", dtype="float32",
                     cache_capacity=0, overflow_policy="error", attention_implementation="eager")
    backend = SentenceTransformersBackend(config=config)
    metadata = backend.prepare()
    client = JevEmbed(config=config, backend=backend)

    def infer(row):
        result = client.evaluate(row["request"])
        answer = result["answers"]["route"]
        choice = answer.get("choice")
        if isinstance(choice, dict):
            choice = choice.get("label", choice.get("value"))
        return {"choice": choice, "noul": answer.get("noul"), "score": answer.get("score"), "raw": result}
    return infer, {"backend": "official JevEmbed/SentenceTransformers/PyTorch", "dtype": "float32", "device": "cpu", "cacheCapacity": 0,
                   "provenance": metadata, "sourceRevision": read_json(ROOT / "artifacts/community-reference/source/JevEmbed/SOURCE.json")["revision"]}


def evaluate(args):
    catalog = read_json(args.catalog)
    spec = next(m for m in catalog["models"] if m["id"] == args.model)
    root = Path(args.model_root)
    folder = root / args.model
    data = ROOT / "artifacts/community-reference/data"
    task = spec["task"]
    corpus = data / ("translation.jsonl" if task == "translation" else "ocr.jsonl" if task == "ocr" else "decision.jsonl")
    rows = [json.loads(line) for line in corpus.read_text("utf-8").splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    for row in rows:
        if "image" in row:
            row["imagePath"] = str(data / row["image"])
    report = {"model": args.model, "task": task, "repo": spec["repo"], "revision": spec["revision"], "referenceOnly": True,
              "maomiInference": "unsupported", "status": "starting", "threadsRequested": args.threads,
              "corpusSha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), "corpusSamples": len(rows),
              "sampleScope": "preliminary-local-comparison", "python": sys.version, "platform": platform.platform(),
              "timestampUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "predictions": []}
    write_json(args.output, report)
    verification_started = time.perf_counter()
    try:
        locked = read_json(root / "catalog.lock.json")
        asset_spec = next(m for m in locked["models"] if m["id"] == args.model)
        if asset_spec["revision"] != spec["revision"] or asset_spec["repo"] != spec["repo"]:
            raise ValueError("Catalog source/revision differs from downloaded lock")
        report["verifiedAssets"] = {}
        for asset in asset_spec["files"]:
            sha = verify(safe_path(folder, asset["file"]), asset)
            if not sha:
                raise ValueError(f"Incomplete or changed asset: {asset['file']}")
            report["verifiedAssets"][asset["file"]] = sha
    except Exception as error:
        report.update(status="asset-verification-failed", error=str(error))
        write_json(args.output, report)
        return 1
    report["assetVerificationMs"] = (time.perf_counter() - verification_started) * 1000
    cpu_start = time.process_time()
    with MemorySampler() as memory:
        try:
            load_start = time.perf_counter()
            if task == "translation":
                infer, settings = translation_backend(spec, folder, args.threads)
            elif task == "ocr":
                infer, settings = ocr_backend(spec, folder, root, args.threads)
            elif spec["reference"] == "jevembed":
                infer, settings = decision_backend(spec, folder, args.threads)
            else:
                raise ValueError("JevOS uses the official CPU server reference runner")
            report.update(loadMs=(time.perf_counter() - load_start) * 1000, settings=settings)
            report["status"] = "loaded"
            write_json(args.output, report)
            for index, row in enumerate(rows):
                started = time.perf_counter()
                try:
                    result = infer(row)
                    result["success"] = True
                except Exception as error:
                    result = {"success": False, "error": str(error), "text": "", "choice": None}
                result.update(id=row["id"], latencyMs=(time.perf_counter() - started) * 1000)
                if index == 0:
                    report["firstInferenceMs"] = result["latencyMs"]
                report["predictions"].append(result)
                report["status"] = "evaluating"
                write_json(args.output, report)
                print(f"{args.model} {index + 1}/{len(rows)} {result['latencyMs']:.1f} ms {result['success']}", flush=True)
            # Exactly the same first input for all warm repeats; no embedding cache.
            warm = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                infer(rows[0])
                warm.append((time.perf_counter() - started) * 1000)
            predictions = report["predictions"]
            workload = [p["latencyMs"] for p in predictions[1:] if p["success"]]
            report["warmWorkload"] = {**percentiles(workload), "requests": len(workload),
                                      "throughputPerSecond": len(workload) * 1000 / sum(workload) if workload else None,
                                      "scope": "Full frozen workload after the first request; different input lengths. Failed requests counted separately, never timed as fast successes."}
            report["warm"] = {**percentiles(warm), "requests": len(warm), "latenciesMs": warm,
                              "throughputPerSecond": len(warm) * 1000 / sum(warm) if warm else None}
            report["successfulSamples"] = sum(p["success"] for p in predictions)
            report["outputLimitHits"] = sum(bool(p.get("hitOutputLimit")) for p in predictions)
            if task == "translation":
                import sacrebleu
                subsets = {}
                for name, include in [("flores", lambda r: r["id"].startswith("flores")), ("boundary", lambda r: not r["id"].startswith("flores"))]:
                    pairs = [(r, p) for r, p in zip(rows, predictions) if include(r)]
                    if pairs:
                        refs = [[r["reference"] for r, _ in pairs]]
                        hyps = [p["text"] for _, p in pairs]
                        subsets[name] = {"samples": len(pairs), "bleu": sacrebleu.corpus_bleu(hyps, refs, tokenize="zh").score,
                                         "chrf": sacrebleu.corpus_chrf(hyps, refs).score,
                                         "literalPass": sum(all(term in p["text"] for term in r["checks"]) for r, p in pairs if r["checks"]),
                                         "literalSamples": sum(bool(r["checks"]) for r, _ in pairs)}
                report["quality"] = subsets
            elif task == "ocr":
                report["quality"] = ocr_scores([(r["truth"], p["text"]) for r, p in zip(rows, predictions)])
            else:
                report["quality"] = decision_scores(rows, predictions)
            report["status"] = "complete" if report["successfulSamples"] == len(rows) else "completed-with-failures"
        except Exception as error:
            report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        wall = time.perf_counter() - load_start
        cpu = time.process_time() - cpu_start
        report.update(processCpuSeconds=cpu, measuredWallSeconds=wall, averageLogicalCoresConsumed=cpu / wall if wall else None,
                      peakWorkingSetBytes=memory.peak_rss, peakPrivateBytes=memory.peak_private)
    report["versions"] = {}
    for package in ("torch", "transformers", "sentence-transformers", "paddlepaddle", "paddleocr", "sacrebleu", "numpy"):
        try:
            report["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    report["measurementNotes"] = "Fresh process; loadMs includes framework imports, tokenizer and model construction, without OS-cache eviction. First request separate. Warm latency on same first input, cache disabled for JevEmbed. CPU F32 except explicitly declared backends. Peak RSS includes framework/load/evaluation. 20ms private-memory sampling is a lower bound; Windows peak working set uses OS high-water. No GPU. No claim of Maomi engine inference."
    write_json(args.output, report)
    return 0 if report["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default=str(Path(__file__).with_name("catalog.json")))
    parser.add_argument("--model-root", default="G:/models/maomi-bench")
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or not 0 <= args.limit <= 10000 or not 0 <= args.repeats <= 1000:
        parser.error("Invalid resource/sample bounds")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["HF_MODULES_CACHE"] = str(Path(args.model_root).resolve() / "_runtime-cache/modules")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
