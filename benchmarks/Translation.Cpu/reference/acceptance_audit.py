"""Check held-out F32 translations against publisher IDs and C# tokenizer replays."""
import argparse
import json
from pathlib import Path

import psutil

from batch_audit import verify_calls
from converted_acceptance import FAMILIES, PROCESSORS, filename
from converted_batch import report_path
from corpus import ROOT, SEED, digest
from score import compare, index_report, score
from summarize import manifest, verify_metrics, verify_tokenizer, write

ENCODER = ROOT.parent / "encoder"


def verify_generation(family, rows):
    eos = 0 if family == "marian" else 2
    for identifier, row in rows.items():
        output = row["output"]
        if output is None:
            if row["status"] != "error":
                raise ValueError("Missing generation: " + identifier)
            continue
        ids = output["ids"]
        if not ids or len(ids) != output["generated"] or len(ids) > 160 or eos in ids[:-1]:
            raise ValueError("Invalid generation length or early EOS: " + identifier)
        if output["limit"] != (row["status"] == "limit"):
            raise ValueError("Inconsistent stop status: " + identifier)
        if (output["limit"] and len(ids) != 160) or (not output["limit"] and ids[-1] != eos):
            raise ValueError("Invalid final token or length at stop: " + identifier)
        if family == "m2m100" and ids[0] != {"en": 128022, "zh": 128102}[row["target"]]:
            raise ValueError("Incorrect forced target tag: " + identifier)


def diagnostic(family, split, samples, direction="en-zh"):
    path = filename(family, split, direction)
    meta = json.loads(path.read_bytes())["summary"]
    corpus = ROOT / "data" / f"{split}.{direction}.jsonl"
    reference = ROOT / "formal/converted" / f"{family}.float32.dev.en-zh.100.w4x1.c8.r0.json"
    previous = json.loads(reference.read_bytes())["summary"]
    for key in ("source", "family", "options", "computeType", "beam", "ct2", "spm"):
        if meta[key] != previous[key]:
            raise ValueError(f"Unexpected {key} in {path.name}")
    expected = dict(affinity=sum(1 << cpu for cpu in PROCESSORS[family]),
                    batchSize=8, clients=8, workers=1, intra=2, beam=1, device="cpu",
                    warmupSuccess=10, seed=SEED, round=0, input=corpus.name, inputSha256=digest(corpus))
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected quality settings in " + path.name)
    rows = index_report(path, samples, 0)
    verify_calls(path, meta, rows)
    verify_generation(family, rows)
    verify_metrics(meta, [row for row in rows.values() if row["status"] == "ok"])
    name = f"{family}.zh-en" if split == "devtest" and direction == "zh-en" else family
    verify_tokenizer(name, rows, ROOT / ("lengths/devtest" if split == "devtest" else "lengths"))
    return path, meta, rows


def dev_crosscheck(family):
    samples = manifest(ROOT / "data/dev.en-zh.jsonl")
    path, meta, rows = diagnostic(family, "dev", samples)
    single = ROOT / "formal/converted" / f"{family}.float32.dev.en-zh.100.w4x1.c8.r0.json"
    result = dict(report=path.name, sha256=digest(path), single=single.name, singleSha256=digest(single),
                  comparison=compare(index_report(single, samples, 0), rows, samples))
    standard = report_path(ROOT / "converted-batched", family, "dev", (8, 1, 4), 0)
    if standard.exists():
        calls = json.loads(standard.read_bytes())["summary"]["calls"]
        same = [sorted(c) for c in calls] == [sorted(c) for c in meta["calls"]]
        result["batch8"] = dict(report=standard.name, sha256=digest(standard), sameBatchMembers=same,
                                **compare(index_report(standard, samples, 0), rows, samples))
    return result


def verify(family, work, direction):
    corpus = ROOT / f"data/devtest.{direction}.jsonl"
    samples = manifest(corpus)
    if len(samples) != 1012:
        raise ValueError("FLORES-200 devtest row count")
    path, meta, ct2 = diagnostic(family, "devtest", samples, direction)
    target = direction.split("-")[1]
    layout = "marian-f32" if family == "marian" else family
    source_hashes = json.loads((ENCODER / "source-ids.json").read_bytes())[family]["nativeSha256"]
    native = []
    scores = []
    native_runs = []
    for version, expected in zip(("base", "check"), source_hashes, strict=True):
        source = work / f"source-{version}" / f"{layout}.json"
        if digest(source) != expected:
            raise ValueError("Native source replay changed: " + str(source))
        ids = json.loads(source.read_bytes())
        report = ENCODER / "quality" / f"{layout}.{direction}.devtest.{version}.json"
        settings = json.loads(report.read_bytes())["summary"]
        if (settings["family"], settings["beam"], settings["clients"]) != (family, 1, 8):
            raise ValueError("Unexpected model or decoding settings in " + report.name)
        platform = "Linux" if family == "m2m100" and direction == "zh-en" else "Windows"
        if platform == "Linux" and settings["affinity"] != 240:
            raise ValueError("Expected Linux CPU 4–7 in " + report.name)
        rows = index_report(report, samples, 0)
        verify_generation(family, rows)
        for identifier, row in rows.items():
            output = row["output"]
            if ct2[identifier]["output"]["sourceIds"] != ids[identifier]:
                raise ValueError("CT2 and Windows source replay differ: " + identifier)
            if output and output["inputTokens"] != len(ids[identifier]):
                raise ValueError("Native input length mismatch: " + identifier)
            if output and platform == "Windows":
                output["sourceIds"] = ids[identifier]
        native_runs.append(dict(platform=platform, assembly=settings["assembly"], affinity=settings["affinity"],
                                report=report.name, windowsSourceReplayMatchesCT2=len(samples)))
        scores.append(score(report, rows, samples, target))
        native.append(rows)
    scores.append(score(path, ct2, samples, target))
    comparisons = [dict(report=item["report"], **compare(native[0], rows, samples))
                   for item, rows in zip(scores[1:], [native[1], ct2], strict=True)]
    if comparisons[0]["mismatches"]:
        raise ValueError("C# generation changed for " + family)
    stem = family if direction == "en-zh" else f"{family}.{direction}"
    result = dict(corpus=corpus.name, corpusSha256=digest(corpus), nativeSourceReplaySha256=source_hashes,
                  publisherIdsSha256=digest(ROOT / "lengths/devtest" / f"{stem}.jsonl"),
                  calls=len(meta["calls"]), scores=scores, comparisons=comparisons)
    if direction == "zh-en":
        result.update(nativeRuns=native_runs, ct2Platform="Windows", sourceReplayPlatform="Windows")
    batch = ENCODER / "quality/marian-f32.en-zh.devtest.batched.json"
    if family == "marian" and batch.exists():
        rows = index_report(batch, samples, 0)
        verify_generation(family, rows)
        comparison = compare(rows, ct2, samples)
        if comparison["mismatches"] or comparison["differences"].get("unavailable_ids"):
            raise ValueError("Batched Marian generation differs from CT2 F32")
        result["nativeBatch"] = dict(score=score(batch, rows, samples, "zh"), comparison=comparison)
    if direction == "zh-en":
        dev = manifest(ROOT / "data/dev.zh-en.jsonl")
        dev_report, _, dev_rows = diagnostic(family, "dev", dev, direction)
        native_report = ENCODER / f"quality/{family}.zh-en.dev.check.json"
        native_dev = index_report(native_report, dev, 0)
        verify_generation(family, native_dev)
        result["devCrosscheck"] = dict(report=dev_report.name, sha256=digest(dev_report),
                                       native=native_report.name, nativeSha256=digest(native_report),
                                       comparison=compare(native_dev, dev_rows, dev))
    elif filename(family, "dev").exists():
        result["devCrosscheck"] = dev_crosscheck(family)
    write(ROOT / f"audit/converted.devtest.{stem}.json", result)
    print(family, scores[-1]["status"], scores[-1]["bleu"], scores[-1]["chrf"], comparisons[1]["differences"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("G:/mt-lab/encoder"))
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--direction", choices=("en-zh", "zh-en"), default="en-zh")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([16, 17])
    for model in args.models:
        if args.direction == "zh-en" and model == "marian":
            continue
        verify(model, args.work, args.direction)
