"""Audit AMD Transformers smoke tests and dev100 against the corresponding BF16 C# runs."""
import argparse
import json
import random

from batch_audit import verify_calls
from corpus import ROOT, SEED, digest
from score import compare, index_report, score
from summarize import manifest, percentile, verify_metrics, verify_tokenizer, write

MODELS = ["plamo", "hunyuan", "index"]
OUT = ROOT / "hf-results"


def validate(model, split):
    smoke = split == "business"
    size, count = (2, 2) if smoke else (8, 100)
    path = OUT / f"{model}.{split}.en-zh.{count}.batch{size}.json"
    corpus = ROOT / f"data/{split}.en-zh.jsonl"
    samples = manifest(corpus)
    if smoke:
        keys = list(samples)
        random.Random(SEED).shuffle(keys)
        samples = {key: samples[key] for key in keys[:count]}
    report = json.loads(path.read_bytes())
    meta = report["summary"]
    rows = index_report(path, samples, None if smoke else 0)
    upstream = ROOT / f"upstream/{model}.business.en-zh.2.r0.json"
    previous = json.loads(upstream.read_bytes())
    for key in ("revision", "modelSha256", "modelClass", "tokenizerClass", "transformers", "torch", "dtype"):
        if meta[key] != previous["summary"][key]:
            raise ValueError(f"{key} changed in {path.name}")
    required = dict(device="cpu", family=model, affinity=15, round=0, seed=SEED, clients=8, workers=1,
                    intra=4, interop=1, batchSize=size, inputSha256=digest(corpus),
                    wheelManifest=digest(ROOT / "hf-linux-wheels.json"), options=previous["results"][0]["options"])
    if any(meta[key] != value for key, value in required.items()):
        raise ValueError("Different settings: " + path.name)
    verify_calls(path, meta, rows)
    valid = [row for row in rows.values() if row["status"] == "ok"]
    verify_metrics(meta, valid)
    for row in rows.values():
        output = row["output"]
        ids = output["ids"]
        if (len(ids) != output["generated"] or len(output["sourceIds"]) != output["inputTokens"]
                or (row["status"] == "ok" and (ids[-1] not in meta["eos"] or len(ids) >= 160))):
            raise ValueError("Token count or stop mismatch: " + row["id"])
    audit = dict(upstreamSha256=digest(upstream), corpusSha256=digest(corpus),
                 calls=len(meta["calls"]), quality=score(path, rows, samples, "zh"))
    if smoke:
        single = {item["id"]: item for item in report["single"]}
        windows = index_report(upstream, samples)
        audit.update(linuxSingleVsBatch=compare(single, rows, samples),
                     windowsSingleVsLinuxSingle=compare(windows, single, samples))
        if not report["identical"] or audit["linuxSingleVsBatch"]["mismatches"]:
            raise ValueError("Smoke test mismatch")
        return audit
    if meta["warmupSuccess"] != 10:
        raise ValueError("Incomplete warmup")
    verify_tokenizer(model, rows)
    audit["metrics"] = {key: meta[key] for key in ("seconds", "rate", "p50", "p95", "p99", "peak",
                                                  "charsPerSecond", "tokensPerSecond", "loadMs", "firstMs")}
    audit["metrics"].update(cpuMsPerRequest=meta["cpuMs"]/len(samples),
                            queueP95=percentile([r["queueMs"] for r in valid], .95),
                            serviceP95=percentile([r["ms"]-r["queueMs"] for r in valid], .95))
    for label in ("base", "release", "batch3"):
        native = ROOT.parent / f"linux/light/{model}.en-zh.dev100.b2.c8.w1.r0.{label}.json"
        native_rows = index_report(native, samples, 0)
        verify_tokenizer(model, native_rows)
        audit[label] = dict(quality=score(native, native_rows, samples, "zh"),
                            nativeVsPublisher=compare(native_rows, rows, samples))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    for family in args.models:
        result = dict(business=validate(family, "business"))
        if not args.smoke_only:
            result["dev"] = validate(family, "dev")
            print(family, result["dev"]["metrics"], result["dev"]["batch3"]["nativeVsPublisher"]["differences"])
        write(ROOT / f"audit/hf-linux.{family}.json", result)
