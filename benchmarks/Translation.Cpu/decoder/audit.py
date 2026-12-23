"""Rebuild the four-core comparison and audit per-sentence and document results."""
import argparse
import csv
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys

from sacrebleu.metrics import BLEU, CHRF

from batch import FAMILIES, HERE, quality_report

REFERENCE = HERE.parent / "reference"
RESULTS = HERE / "results"
sys.path.insert(0, str(REFERENCE))
from score import audit, compare, index_report, score


def read_cases(split, direction):
    path = REFERENCE / "data" / f"{split}.{direction}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    return {row["id"]: row for row in rows}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def compare_matrix(model, cycle=0):
    suffix = f".r{cycle}" if cycle else ""
    reports = [HERE.parent / "matrix" / f"{model}.en-zh.dev100.b2.c8.w1.r{cycle}.{version}.json"
               for version in ("base", "candidate")]
    reports.append(RESULTS / "batch" / f"{model}.en-zh.dev100.c8.batch3{suffix}.json")
    data = audit(REFERENCE / "data/dev.en-zh.jsonl", reports, cycle=cycle)
    save(RESULTS / "batch" / f"{model}{suffix}.audit.json", data)
    for path, scores in zip(reports, data["scores"], strict=True):
        report = json.loads(path.read_bytes())
        summary = report["summary"]
        rows = [row for row in report["results"] if row["status"] == "ok"]
        n = len(rows)
        seconds = summary["seconds"]
        yield dict(file=path.name, count=summary["count"], success=n, seconds=seconds, rate=n / seconds,
                   charsPerSecond=sum(r["chars"] for r in rows) / seconds,
                   tokensPerSecond=sum(r["output"]["generated"] for r in rows) / seconds,
                   queueP95=percentile([r["queueMs"] for r in rows], .95),
                   serviceP95=percentile([r["ms"] - r["queueMs"] for r in rows], .95),
                   p50=median(r["ms"] for r in rows), p95=summary["p95"], p99=summary["p99"],
                   loadMs=summary.get("metadata", summary)["loadMs"], firstMs=summary["firstMs"],
                   cpuMsPerSuccess=summary["cpuMs"] / n, busyCores=summary["busyCores"],
                   bytesPerSuccess=summary["allocatedBytes"] / n, peak=summary["peak"], rss=summary["rss"],
                   bleu=scores["bleu"], chrf=scores["chrf"])
    assert all(entry["matchingRows"] == 100 for entry in data["comparisons"]), model


def summarize_rounds(rows):
    metrics = {}
    for key in ("rate", "charsPerSecond", "tokensPerSecond", "p50", "p95", "p99", "queueP95", "serviceP95",
                "cpuMsPerSuccess", "busyCores", "bytesPerSuccess", "peak", "rss"):
        values = [r[key] for r in rows]
        metrics[key] = dict(median=median(values), minimum=min(values), maximum=max(values))
    return metrics


def compare_short_requests(model, rounds):
    directory = RESULTS / "batch"
    cases = {}
    for cycle, run in enumerate(rounds):
        report = json.loads((directory / run["file"]).read_bytes())
        for batch, group in groupby(report["results"], key=lambda r: r["batch"]):
            rows = list(group)
            if len(rows) != 3:
                continue
            longest = max(r["output"]["generated"] for r in rows)
            for row in rows:
                if row["group"] != "q1":
                    continue
                observations = cases.setdefault(row["id"], [])
                observations.append(dict(
                    cycle=cycle, batch=batch, peers=[r["id"] for r in rows if r is not row],
                    withQ5=any(r["group"] == "q5" for r in rows), serviceMs=row["ms"] - row["queueMs"],
                    generated=row["output"]["generated"], remainingSteps=longest - row["output"]["generated"]))
    counts = {}
    for with_longest in (False, True):
        observations = [r for history in cases.values() for r in history if r["withQ5"] == with_longest]
        counts["withQ5" if with_longest else "withoutQ5"] = dict(
            count=len(observations), serviceMedianMs=median(r["serviceMs"] for r in observations),
            remainingStepsMedian=median(r["remainingSteps"] for r in observations))
    differences = {}
    for identifier, history in cases.items():
        with_long = [r["serviceMs"] for r in history if r["withQ5"]]
        without_long = [r["serviceMs"] for r in history if not r["withQ5"]]
        if with_long and without_long:
            differences[identifier] = median(with_long) - median(without_long)
    save(directory / f"{model}.short.json", dict(
        groups=counts, pairedDifferenceMs=differences, pairedMedianMs=median(differences.values()),
        slowerWithQ5=sum(delta > 0 for delta in differences.values()), cases=cases))


def compare_rounds(model):
    measured = [list(compare_matrix(model, cycle)) for cycle in range(3)]
    groups = {}
    for index, name in enumerate(("base", "candidate", "batch")):
        rows = [cycle[index] for cycle in measured]
        root = RESULTS / "batch" if name == "batch" else HERE.parent / "matrix"
        hashes = {json.loads((root / row["file"]).read_bytes())["summary"]["assembly"] for row in rows}
        if len(hashes) != 1:
            raise ValueError(f"Model assembly changed between rounds for {model} {name}.")
        groups[name] = dict(assembly=hashes.pop(), metrics=summarize_rounds(rows), runs=rows)
    compare_short_requests(model, groups["batch"]["runs"])
    save(RESULTS / "batch" / f"{model}.rounds.json", groups)
    return groups


def compare_capacity(model):
    samples = read_cases("dev", "en-zh")
    directory = RESULTS / "batch"
    regular = directory / f"{model}.en-zh.dev100.c8.batch3.json"
    reference = index_report(regular, samples, cycle=0)
    assembly = json.loads(regular.read_bytes())["summary"]["assembly"]
    measured = []
    for clients, cycle in ((1, 0), (8, 0), (8, 1), (8, 2), (32, 0)):
        suffix = f".r{cycle}" if cycle else ""
        path = directory / f"{model}.en-zh.dev100.c{clients}.batch3{suffix}.json"
        predictions = index_report(path, samples, cycle)
        summary = json.loads(path.read_bytes())["summary"]
        assert summary["assembly"] == assembly and summary["clients"] == clients
        assert summary["metadata"]["permits"] == 4 and summary["metadata"]["mask"] == "85"
        rows = [r for r in predictions.values() if r["status"] == "ok"]
        seconds = summary["seconds"]
        latencies = [r["ms"] for r in rows]
        assert len(rows) == summary["success"]
        longest = {}
        for row in rows:
            batch = row["batch"]
            longest[batch] = max(longest.get(batch, 0), row["output"]["generated"])
        generated = sum(r["output"]["generated"] for r in rows)
        measured.append(dict(
            **score(path, predictions, samples, "zh"), **compare(reference, predictions, samples),
            clients=clients, cycle=cycle, batches=summary["batches"], seconds=seconds,
            sameBatchesAsEightClientsRoundZero=all(
                (prediction["batch"], prediction["size"]) == (reference[key]["batch"], reference[key]["size"])
                for key, prediction in predictions.items()),
            rate=len(rows)/seconds, charsPerSecond=sum(r["chars"] for r in rows)/seconds,
            tokensPerSecond=generated/seconds, generated=generated, sumOfBatchMaxima=sum(longest.values()),
            withinSeconds={str(limit): sum(ms <= limit*1000 for ms in latencies) / seconds
                           for limit in (1, 5, 10, 30)},
            p50=median(latencies), p95=percentile(latencies, .95), p99=percentile(latencies, .99),
            queueP95=percentile([r["queueMs"] for r in rows], .95),
            serviceP95=percentile([r["ms"] - r["queueMs"] for r in rows], .95),
            cpuMsPerSuccess=summary["cpuMs"]/len(rows), busyCores=summary["busyCores"],
            bytesPerSuccess=summary["allocatedBytes"]/len(rows), peak=summary["peak"], rss=summary["rss"]))
    repeated = [r for r in measured if r["clients"] == 8]
    metrics = summarize_rounds(repeated)
    save(directory / f"{model}.capacity.json", dict(reference=regular.name, eightClients=metrics,
                                                   upstreamPrompts=check_prompts(model, "dev", reference), runs=measured))
    assert all(r["matchingRows"] == len(samples) for r in measured), model
    return metrics


def check_prompts(model, split, predictions, pair="en-zh"):
    directory = REFERENCE / "lengths"
    if split == "devtest":
        directory /= "devtest"
    suffix = ".zh-en" if split == "devtest" and pair == "zh-en" else ""
    file = directory / f"{model}{suffix}.jsonl"
    expected = {r["id"]: r for r in map(json.loads, file.read_bytes().splitlines())}
    mismatches = []
    source_counts = {}
    for key, prediction in predictions.items():
        output = prediction["output"] or {}
        ids = output.get("sourceIds", [])
        if output.get("sourceTokens") != expected[key]["raw"]:
            source_counts[key] = dict(raw=expected[key]["raw"], reported=output.get("sourceTokens"))
        digest = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
        if len(ids) != expected[key]["input"] or digest != expected[key]["inputIdsSha256"]:
            mismatches.append(key)
    return dict(file=file.relative_to(REFERENCE).as_posix(), sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                matched=len(predictions) - len(mismatches), mismatches=mismatches, sourceCountDifferences=source_counts)


def audit_quality(model, scope):
    split, size = ("dev", 100) if scope == "reverse" else ("devtest", 1012)
    pair = "en-zh" if scope == "acceptance" else "zh-en"
    directory = RESULTS / scope
    corpus = REFERENCE / f"data/{split}.{pair}.jsonl"
    report = quality_report(scope, f"{model}.{pair}.{split}{size}.c8.batch3.json")
    manifest = read_cases(split, pair)
    if len(manifest) != size:
        raise ValueError(f"Incomplete FLORES {split} manifest.")
    predictions = index_report(report, manifest, cycle=0)
    data = audit(corpus, [report], cycle=0)
    data["upstreamPrompts"] = check_prompts(model, split, predictions, pair)
    if pair == "zh-en":
        data["mixedHan"] = [key for key, row in predictions.items()
                            if re.search(r"[\u3400-\u9fff]", (row["output"] or {}).get("text", ""))]
    save(directory / f"{model}.audit.json", data)
    scores = data["scores"][0]
    eos = {"plamo": {1, 16}, "hunyuan": {120020}, "index": {248044, 248046}}[model]
    bleu, chrf = BLEU(tokenize="13a" if pair == "zh-en" else "zh", effective_order=True), CHRF()
    with (directory / f"{model}.sentences.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "status", "inputTokens", "generated", "lastId", "sentenceBLEU", "sentenceChrF", "flags"])
        for identifier, sample in manifest.items():
            row = predictions[identifier]
            output = row["output"] or {}
            ids = output.get("ids", [])
            if output:
                assert len(output["sourceIds"]) == output["inputTokens"] <= 512
                assert len(ids) == output["generated"] <= 160 and ids[-1] in eos
                assert all(token not in eos for token in ids[:-1])
                assert output["limit"] == (row["status"] == "limit")
            text = output["text"] if row["status"] == "ok" else ""
            references = [sample["reference"]]
            flags = list(scores["reviewFlags"].get(identifier, []))
            if identifier in data.get("mixedHan", []):
                flags.append("mixedHan")
            writer.writerow([identifier, row["status"], output.get("inputTokens"), output.get("generated"),
                             ids[-1] if ids else None, bleu.sentence_score(text, references).score,
                             chrf.sentence_score(text, references).score,
                             "|".join(flags)])
    return scores


def compare_documents(model, direction):
    path = RESULTS / "documents" / f"{model}.{direction}.json"
    report = json.loads(path.read_bytes())
    assert report["pair"] == direction
    upstream = json.loads((REFERENCE / "upstream" / f"{model}.business.{direction}.2.r0.json").read_bytes())
    for key, split in (("business", "business"), ("document", "segments")):
        group = report[key]
        if group is None:
            continue
        samples = read_cases(split, direction)
        if key == "document":
            whole = read_cases("long", direction)[group["id"]]
            samples = {identifier: samples[identifier] for identifier in whole["segments"]}
            paragraphs = {}
            for row in group["rows"]:
                paragraphs.setdefault(row["paragraph"], []).append(row["output"]["text"])
            sep = " " if direction.endswith("-en") else ""
            assert group["joined"] == "\n\n".join(sep.join(p) for p in paragraphs.values())
        assert list(samples) == [row["id"] for row in group["rows"]]
        predictions = {}
        for row in group["rows"]:
            item = samples[row["id"]]
            for field in ("document", "paragraph", "sentence", "subtitleId", "startMs", "endMs"):
                assert item.get(field) == row[field]
            data = row["output"]
            assert data["cache"] == len(data["ids"]) - 1
            assert 0 < data["prompt"] <= 512
            predictions[row["id"]] = row
        if key == "business":
            for ref in upstream["results"]:
                prediction = predictions[ref["id"]]["output"]
                ids = ref["output"]["sourceIds"] + ref["output"]["ids"]
                assert prediction["ids"] == ids and prediction["text"] == ref["output"]["text"]
        result = score(path, predictions, samples, direction.split("-")[1])
        result.update(group=group["id"], ms=group["ms"], maxPrompt=max(row["output"]["prompt"] for row in group["rows"]))
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--scope", choices=("matrix", "rounds", "capacity", "acceptance", "reverse",
                                            "reverse-acceptance", "documents", "all"), default="all")
    args = parser.parse_args()
    for name in args.models:
        if args.scope in ("rounds", "all"):
            groups = compare_rounds(name)
            print(name, {label: group["metrics"]["rate"] for label, group in groups.items()})
        if args.scope in ("matrix", "all"):
            matrix = list(compare_matrix(name)) if args.scope == "matrix" else [g["runs"][0] for g in groups.values()]
            with (RESULTS / "batch" / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(matrix[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(matrix)
            print(name, [(r["success"], round(r["rate"], 4), round(r["p95"])) for r in matrix])
        if args.scope in ("capacity", "all"):
            metrics = compare_capacity(name)
            print(name, metrics["rate"], metrics["p95"])
        for scope in ("acceptance", "reverse", "reverse-acceptance"):
            if args.scope in (scope, "all"):
                scores = audit_quality(name, scope)
                print(name, scope, scores["status"], scores["bleu"], scores["chrf"])
        if args.scope in ("documents", "all"):
            checks = [row for direction in ("en-zh", "zh-en") for row in compare_documents(name, direction)]
            save(RESULTS / "documents" / (name + ".audit.json"), checks)
            print(name, [(r["group"], r["success"], r["missingLiterals"]) for r in checks])
