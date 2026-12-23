"""Recompute per-round performance and verify row identities, tokenizers and independent conversions."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct

from corpus import ROOT, digest
from score import audit, compare, index_report


def write(location, data):
    location.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")


def manifest(path):
    return {row["id"]: row for row in map(json.loads, path.read_bytes().splitlines())}


def percentile(items, p):
    return sorted(items)[math.ceil(p * len(items))-1]


def stats(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def verify_metrics(meta, ok):
    seconds = meta["seconds"]
    latency = [row["ms"] for row in ok]
    expected = dict(rate=len(ok)/seconds, busyCores=meta["cpuMs"]/1000/seconds,
                    charsPerSecond=sum(row["chars"] for row in ok)/seconds,
                    tokensPerSecond=sum(row["output"]["generated"] for row in ok)/seconds,
                    p50=percentile(latency, .50), p95=percentile(latency, .95),
                    p99=percentile(latency, .99))
    for metric, value in expected.items():
        if not math.isclose(meta[metric], value):
            raise ValueError(f"{metric} mismatch in {meta['input']}")


def aggregate():
    groups = defaultdict(list)
    canonical = {}
    for path in sorted((ROOT / "formal").glob("*/*.json")):
        report = json.loads(path.read_bytes())
        meta = report["summary"]
        corpus = ROOT / "data" / meta["input"]
        if digest(corpus) != meta["inputSha256"] or meta["affinity"] != 85:
            raise ValueError("Unexpected corpus or processors")
        samples = manifest(corpus)
        rows = index_report(path, samples, cycle=meta["round"])
        if meta["input"].startswith("dev."):
            verify_tokenizer(meta["family"], rows)
        key = (meta["family"], meta["input"], meta["beam"], meta["computeType"])
        if key in canonical and compare(canonical[key], rows, samples)["mismatches"]:
            raise ValueError(f"Nondeterministic CT2 outputs in {path}")
        canonical[key] = rows
        ok = [row for row in rows.values() if row["status"] == "ok"]
        summary = {k: meta[k] for k in ["rate", "charsPerSecond", "tokensPerSecond", "p50", "p95", "p99",
                                        "seconds", "cpuMs", "busyCores", "peak", "rss", "firstMs", "loadMs"]}
        summary["cpuMsPerRequest"] = meta["cpuMs"]/len(rows)
        summary["queueP95"] = percentile([row["queueMs"] for row in ok], .95)
        summary["serviceP95"] = percentile([row["ms"] - row["queueMs"] for row in ok], .95)
        summary["successWithin1sPerSecond"] = sum(row["ms"] <= 1000 for row in ok)/meta["seconds"]
        for stage in ["encodeMs", "translateMs", "decodeMs"]:
            summary[stage + "P50"] = median(row["output"][stage] for row in ok)
        verify_metrics(meta, ok)
        by_length = defaultdict(list)
        for row in ok:
            by_length[row["group"]].append(row["ms"])
        for bucket, latency in sorted(by_length.items()):
            summary[bucket + "Success"] = len(latency)
            summary[bucket + "P50"] = percentile(latency, .50)
            summary[bucket + "P95"] = percentile(latency, .95)
        group = ".".join([path.parent.name, meta["family"], corpus.stem, f"b{meta['beam']}",
                          f"w{meta['workers']}x{meta['intra']}", f"c{meta['clients']}"])
        groups[group].append(dict(path=path.relative_to(ROOT).as_posix(), round=meta["round"],
                                  success=meta["success"], count=meta["count"], metrics=summary))
    result = {}
    for group, rounds in groups.items():
        if len({r["round"] for r in rounds}) != len(rounds):
            raise ValueError("Duplicate round")
        metrics = {key: stats([entry["metrics"][key] for entry in rounds]) for key in rounds[0]["metrics"]}
        result[group] = dict(rounds=rounds, metrics=metrics)
    write(ROOT / "audit/performance.json", result)
    print("Performance groups checked", len(groups))


def verify_tokenizer(family, rows, directory=ROOT / "lengths"):
    lengths = manifest(directory / (family + ".jsonl"))
    for identifier, row in rows.items():
        if row["output"] is None:
            continue
        if row["output"]["inputTokens"] != lengths[identifier]["input"]:
            raise ValueError("Input count mismatch: " + identifier)
        source = row["output"].get("sourceIds")
        if source is not None:
            signature = hashlib.sha256(struct.pack(f"<{len(source)}i", *source)).hexdigest()
            if signature != lengths[identifier]["inputIdsSha256"]:
                raise ValueError("Source token ID mismatch: " + identifier)


def crosscheck():
    receipts = []
    for ct_path in sorted((ROOT / "converted").glob("*.json")):
        family, _, split, pair, size, *_ = ct_path.name.split(".")
        hf_path = ROOT / "upstream" / f"{family}.{split}.{pair}.{size}.r0.json"
        ct2 = json.loads(ct_path.read_bytes())
        hf = json.loads(hf_path.read_bytes())
        rows = {r["id"]: r for r in ct2["results"]}
        expected = {r["id"]: r for r in hf["results"]}
        if len(rows) != int(size) or set(rows) != set(expected):
            raise ValueError("Upstream sample mismatch")
        if ct2["summary"]["source"]["modelSha256"] != hf["summary"]["modelSha256"]:
            raise ValueError("Checkpoint mismatch")
        receipt = dict(ct2=ct_path.name, hf=hf_path.name, **compare(expected, rows, rows))
        receipt["native"] = []
        native = "marian-f32" if family == "marian" else family
        corpus = manifest(ROOT / "data" / f"{split}.{pair}.jsonl")
        for label in ("base", "check"):
            path = ROOT.parent / "encoder/quality" / f"{native}.{pair}.{split}.{label}.json"
            if path.exists():
                candidate = index_report(path, corpus, cycle=0)
                receipt["native"].append(dict(report=path.name, sha256=digest(path),
                                              **compare(expected, candidate, expected)))
        receipts.append(receipt)
    write(ROOT / "audit/converted-smoke.json", receipts)


def model_matrix():
    corpus = ROOT / "data/dev.en-zh.jsonl"
    for path in sorted((ROOT / "formal/converted").glob("*.dev.en-zh.*.r0.json")):
        family = path.name.split(".")[0]
        native = "marian-*" if family == "marian" else family
        candidates = sorted((ROOT.parent / "matrix").glob(f"{native}.en-zh.dev100.*.r0.*.json"))
        for candidate in candidates:
            rows = index_report(candidate, manifest(corpus), 0)
            verify_tokenizer(family, rows)
        write(ROOT / "audit" / f"converted.{family}.json", audit(corpus, [path, *candidates], 0))


def business():
    for pair in ["en-zh", "zh-en"]:
        reports = [ROOT.parent / "features" / f"qingyi.{pair}.business20.b2.c8.w4.r0.{label}.json"
                   for label in ["base", "check"]]
        if not all(path.exists() for path in reports):
            continue
        reports.append(ROOT / "acceptance" / f"ct2.business.{pair}.b2.w4x1.c8.r0.json")
        assessment = audit(ROOT / "data" / f"business.{pair}.jsonl", reports, 0)
        write(ROOT / "audit" / f"paired.business.{pair}.json", assessment)


def native_reports(folder, pair, split, beam):
    size = {"dev": 100, "devtest": 1012}[split]
    pattern = f"qingyi.{pair}.{split}{size}.b{beam}.c8.w4.r0.*.json"
    return sorted((ROOT.parent / folder).glob(pattern))


def verify_native_batches(corpus, pair, release):
    files = sorted((ROOT.parent / "paired").glob(f"qingyi.{pair}.devtest1012.b2.c8.w*.r0.size*.json"))
    if not files:
        return
    samples = manifest(corpus)
    original = index_report(release, samples, 0)
    batches = []
    for path in files:
        meta = json.loads(path.read_bytes())["summary"]
        rows = index_report(path, samples, 0)
        size = meta["size"]
        if (meta["beam"], meta["clients"], meta["family"]) != (2, 8, "qingyi"):
            raise ValueError("Unexpected batch settings in " + path.name)
        for position, row in enumerate(rows.values()):
            expected = min(size, len(samples) - position // size * size)
            if row["batch"] != position // size or row["size"] != expected:
                raise ValueError("Unexpected batch grouping in " + path.name)
        batches.append(dict(report=path.name, sha256=digest(path), size=size, affinity=meta["affinity"],
                            success=meta["success"], **compare(original, rows, samples)))
    result = dict(corpusSha256=digest(corpus), reference=release.name, referenceSha256=digest(release),
                  batches=batches)
    replay = ROOT.parent / "validation" / f"pair-replay.devtest.{pair}.json"
    if replay.exists():
        measured = json.loads(replay.read_bytes())
        baseline = ROOT / "acceptance" / f"replay.devtest.{pair}.base.json"
        expected = index_report(baseline, samples, 0)
        records = measured["results"]
        if (measured["baseline"] != digest(baseline) or len(records) != len(samples)
                or {row["id"] for row in records} != set(samples)):
            raise ValueError("Unexpected diagnostic corpus in " + replay.name)
        for item in records:
            output = item["result"]
            old = expected[item["id"]]["output"]
            actual = (output["inputIds"], output["outputIds"], output["text"], output["reachedTokenLimit"])
            if actual != (old["sourceIds"], old["ids"], old["text"], old["limit"]):
                raise ValueError("Native batch ID mismatch in " + item["id"])
        result["diagnostic"] = dict(report=replay.name, sha256=digest(replay), matchingRows=len(records),
                                    baselineSha256=measured["baseline"], assembly=measured["assembly"])
    write(ROOT / "audit" / f"native-batches.devtest.{pair}.json", result)
    if any(item["mismatches"] for item in batches):
        raise ValueError("Native batch output changed in " + pair)


def qualification():
    for pair in ["en-zh", "zh-en"]:
        corpus = ROOT / "data" / f"devtest.{pair}.jsonl"
        acceptance = native_reports("acceptance", pair, "devtest", 2)
        builds = {path.stem.split(".")[-1]: path for path in acceptance}
        if "release" in builds:
            # Keep the timed binaries' actual fields. No output IDs are inferred for release.
            result = audit(corpus, acceptance, 0)
            if "v5" in builds:
                samples = manifest(corpus)
                before = index_report(builds["v5"], samples, 0)
                after = index_report(builds["release"], samples, 0)
                result["v5VsRelease"] = compare(before, after, samples)
            write(ROOT / "audit" / f"release.devtest.{pair}.json", result)
            if any(item["mismatches"] for item in result["comparisons"]):
                raise ValueError("Native Beam 2 regression in " + pair)
            verify_native_batches(corpus, pair, builds["release"])
            single = ROOT / "acceptance" / f"ct2.devtest.{pair}.b2.w4x1.c8.r0.json"
            paired = audit(corpus, [builds["base"], builds["release"], single], 0)
            write(ROOT / "audit" / f"paired.devtest.{pair}.json", paired)
        for split in ["dev", "devtest"]:
            greedy = native_reports("greedy", pair, split, 1)
            if not greedy:
                continue
            reference = ROOT / ("acceptance" if split == "devtest" else "formal/dev")
            one = reference / f"ct2.{split}.{pair}.b1.w4x1.c8.r0.json"
            two = reference / f"ct2.{split}.{pair}.b2.w4x1.c8.r0.json"
            native_two = builds["base"] if split == "devtest" else (
                ROOT.parent / f"quiet/qingyi.{pair}.dev100.b2.c8.w4.r0.base.json")
            reports = [*greedy, one, native_two, two]
            source = ROOT / "data" / f"{split}.{pair}.jsonl"
            result = audit(source, reports, 0)
            samples = manifest(source)
            rows = [index_report(path, samples, 0) for path in reports]
            for path, item, values in zip(reports, result["scores"], rows, strict=True):
                meta = json.loads(path.read_bytes())["summary"]
                beam = 2 if path in (native_two, two) else 1
                if meta["beam"] != beam or meta["clients"] != 8 or meta["workers"] != 4:
                    raise ValueError("Unexpected QingYi beam or concurrency in " + path.name)
                item.update(beam=beam, affinity=meta["affinity"],
                            generated=sum((row["output"] or {}).get("generated", 0) for row in values.values()))
            if len(greedy) == 2 and result["comparisons"][0]["mismatches"]:
                raise ValueError("Greedy native generation changed in " + pair)
            result["ct2Beam1ToBeam2"] = compare(rows[-3], rows[-1], samples)
            write(ROOT / "audit" / f"greedy.{split}.{pair}.json", result)


def verify_rotation():
    receipts = []
    for path in sorted((ROOT.parent / "final").glob("ct2.dev.*.json")):
        meta = json.loads(path.read_bytes())["summary"]
        pair = meta["input"].split(".")[1]
        clients = meta["clients"]
        cycle = meta["round"]
        corpus = ROOT / "data" / meta["input"]
        if not meta["fifo"] or meta["inputSha256"] != digest(corpus):
            raise ValueError("Unpaired reference " + path.name)
        samples = manifest(corpus)
        previous = ROOT / "formal" / ("dev" if clients == 1 else "fifo") / path.name
        old_rows = index_report(previous, samples, cycle)
        new_rows = index_report(path, samples, cycle)
        if compare(old_rows, new_rows, samples)["mismatches"]:
            raise ValueError("Reference generation changed in " + path.name)
        prefix = f"qingyi.{pair}.dev100.b2.c{clients}.w{min(clients, 4)}.r{cycle}"
        native = [path.parent / f"{prefix}.{label}.json" for label in ["base", "release"]]
        if not all(report.exists() for report in native):
            continue
        base, release = [index_report(report, samples, cycle) for report in native]
        for report in [*native, path]:
            summary = json.loads(report.read_bytes())["summary"]
            if (summary["affinity"], summary["beam"], summary["clients"]) != (85, 2, clients):
                raise ValueError("Configuration mismatch in " + report.name)
        changes = compare(base, release, samples)
        if changes["mismatches"]:
            raise ValueError("Native generation changed in " + prefix)
        reference = compare(release, new_rows, samples)
        receipts.append(dict(pair=pair, clients=clients, round=cycle, count=len(samples),
                             sha256={item.name: digest(item) for item in [*native, path]},
                             independentReport=previous.relative_to(ROOT).as_posix(),
                             independentHash=digest(previous), referenceMatchingRows=len(samples),
                             nativeMatchingRows=changes["matchingRows"], nativeDifferences=changes["differences"],
                             nativeVsReference=reference["differences"]))
    if receipts:
        write(ROOT / "audit/final-series.json", receipts)


def verify_converted_rotation():
    directory = ROOT.parent / "light-final"
    corpus = ROOT / "data/dev.en-zh.jsonl"
    samples = manifest(corpus)
    receipts = []
    for path in sorted(directory.glob("*.float32.dev.en-zh.*.json")):
        meta = json.loads(path.read_bytes())["summary"]
        family = meta["family"]
        model = "marian-f32" if family == "marian" else family
        cycle = meta["round"]
        native = [directory / f"{model}.en-zh.dev100.b2.c8.w4.r{cycle}.{tag}.json" for tag in ["base", "release"]]
        if not all(p.exists() for p in native):
            continue
        selection = json.loads((ROOT / "formal/converted-choices.json").read_bytes())[family]
        if [meta["workers"], meta["intra"]] != selection or meta["inputSha256"] != digest(corpus):
            raise ValueError("Unexpected tuning or corpus in " + path.name)
        for report in [path, *native]:
            summary = json.loads(report.read_bytes())["summary"]
            if (summary["affinity"], summary["clients"]) != (85, 8):
                raise ValueError("Resource mismatch in " + report.name)
        ref, base, release = [index_report(p, samples, cycle) for p in [path, *native]]
        verify_tokenizer(family, ref)
        old = next((ROOT / "formal/converted").glob(f"{family}.*.r{cycle}.json"))
        if compare(index_report(old, samples, cycle), ref, samples)["mismatches"]:
            raise ValueError("Converted engine generation changed in " + path.name)
        if compare(base, release, samples)["mismatches"]:
            raise ValueError("Native generation changed in " + native[-1].name)
        receipts.append(dict(family=family, round=cycle, count=len(samples),
                             sha256={item.name: digest(item) for item in [path, *native]},
                             independentHash=digest(old), referenceMatchingRows=len(samples),
                             nativeMatchingRows=len(samples), nativeVsReference=compare(release, ref, samples)))
    if receipts:
        write(ROOT / "audit/light-final.json", receipts)


if __name__ == "__main__":
    (ROOT / "audit").mkdir(exist_ok=True)
    aggregate()
    crosscheck()
    model_matrix()
    business()
    qualification()
    verify_rotation()
    verify_converted_rotation()
