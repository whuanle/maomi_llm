"""Audit the exact QingYi dev100 cohorts used for the eight-client capacity comparison."""
import json
import math

from batch_audit import verify_calls
from batch_ct2 import PAIRS, ROOT, filename
from corpus import SEED, digest
from replay import verify_trace
from score import compare, index_report
from summarize import manifest, percentile, verify_metrics, verify_tokenizer, write


BENCH = ROOT.parent


def receipt(path):
    return dict(path=path.relative_to(BENCH).as_posix(), sha256=digest(path))


def native_ids(pair, cycle, samples, measured):
    baseline = BENCH / f"trace/{pair}.base.json"
    replay = BENCH / f"validation/pair-replay.dev.{pair}.json"
    report = json.loads(replay.read_bytes())
    if report["baseline"] != digest(baseline) or report["verified"] != len(samples):
        raise ValueError("Missing RunBatch replay provenance")
    rows = index_report(baseline, samples, 0)
    if compare(measured, rows, samples)["mismatches"]:
        raise ValueError("Diagnostic output differs from timing")
    if [r["id"] for r in report["results"]] != list(samples):
        raise ValueError("RunBatch replay order changed")
    for item in report["results"]:
        out = rows[item["id"]]["output"]
        replayed = item["result"]
        if (out["sourceIds"], out["ids"], out["text"], out["limit"], out["sourceTokens"], out["generated"]) != (
                replayed["inputIds"], replayed["outputIds"], replayed["text"], replayed["reachedTokenLimit"],
                replayed["sourceTokenCount"], replayed["generatedTokenCount"]):
            raise ValueError("RunBatch token mismatch in " + item["id"])
    verify_tokenizer("qingyi", rows)
    traces = {}
    for version in ("base", "pair"):
        path = BENCH / f"trace/{pair}.r{cycle}.{version}.jsonl"
        items = [json.loads(line) for line in path.read_bytes().splitlines()]
        if [item["id"] for item in items] != list(measured):
            raise ValueError("Single-core diagnostic order changed in " + path.name)
        verify_trace(rows.values(), {item["id"]: item for item in items}, compare_ids=True)
        traces[version] = receipt(path)
    return rows, dict(baseline=receipt(baseline), runBatch=receipt(replay), singleCore=traces,
                      diagnosticAssembly=report["assembly"])


def differences(left, right, samples):
    result = compare(left, right, samples)
    deltas = []
    for item in result["mismatches"]:
        identifier = item["id"]
        a, b = left[identifier]["output"], right[identifier]["output"]
        item["beforeGenerated"], item["afterGenerated"] = a["generated"], b["generated"]
        deltas.append(b["generated"] - a["generated"])
        if a["text"] != b["text"]:
            first = next((i for i, (x, y) in enumerate(zip(a["text"], b["text"])) if x != y),
                         min(len(a["text"]), len(b["text"])))
            item["firstCharacterDifference"] = first
    result["generatedDelta"] = dict(net=sum(deltas), absolute=sum(map(abs, deltas)),
                                    longer=sum(n > 0 for n in deltas), shorter=sum(n < 0 for n in deltas),
                                    maxAbsolute=max(map(abs, deltas), default=0))
    return result


def round_audit(linux, pair, cycle, configs):
    directory = BENCH / ("linux" if linux else "quiet")
    corpus = ROOT / f"data/dev.{pair}.jsonl"
    samples = manifest(corpus)
    stem = f"qingyi.{pair}.dev100.b2.c8.w4.r{cycle}"
    files = {name: (directory / "dev" if linux else directory) / f"{stem}.{name}.json"
             for name in ("base", "release")}
    for name, size in (("pair", 1), ("double", 2)):
        files[name] = directory / "paired" / f"{stem}.size{size}.json" if linux else directory / f"{stem}.{name}.json"
    for name, config in configs.items():
        files[name] = filename("dev", pair, config, cycle, directory / "batched" if linux else directory)
    records, runs = {}, {}
    reference_identity = None
    for name, path in files.items():
        meta = json.loads(path.read_bytes())["summary"]
        if (meta["affinity"], meta["clients"], meta["beam"], meta["family"], meta["success"]) != (
                15 if linux else 85, 8, 2, "qingyi", 100):
            raise ValueError("Wrong benchmark settings in " + path.name)
        rows = index_report(path, samples, cycle)
        verify_tokenizer("qingyi", rows)
        if not math.isclose(meta["rate"], 100 / meta["seconds"]) or (
                meta["p95"] != percentile([row["ms"] for row in rows.values()], .95)):
            raise ValueError("Throughput or P95 mismatch in " + path.name)
        if name in configs:
            if [meta["batchSize"], meta["workers"], meta["intra"]] != configs[name] or (
                    meta["inputSha256"], meta["computeType"], meta["round"]) != (digest(corpus), "int8_float32", cycle):
                raise ValueError("Unexpected CT2 layout or corpus in " + path.name)
            verify_calls(path, meta, rows)
            verify_metrics(meta, list(rows.values()))
            if (meta["device"], meta["fifo"], meta["seed"], meta["options"]["beam_size"]) != (
                    "cpu", True, SEED + cycle, 2):
                raise ValueError("CT2 device, admission, seed or beam changed in " + path.name)
            identity = {key: meta[key] for key in ("hashes", "options", "assembly", "ct2", "spm", "computeType")}
            if "nativeBinaries" in meta:
                identity["nativeBinaries"] = meta["nativeBinaries"]
            if reference_identity is None:
                reference_identity = identity
            elif identity != reference_identity:
                raise ValueError("CT2 single and batch identities differ")
        elif "size" in meta:
            size = 2 if name == "double" else 1
            if meta["size"] != size or meta["permits"] > 4 or any(
                    (row["batch"], row["size"]) != (i // size, size) for i, row in enumerate(rows.values())):
                raise ValueError("Unexpected native groups in " + path.name)
        elif meta["workers"] != 4 or name == "double":
            raise ValueError("Unexpected native worker count in " + path.name)
        for row in rows.values():
            out = row["output"]
            if out.get("ids") is not None and len(out["ids"]) != out["generated"]:
                raise ValueError("Invalid output length in " + path.name)
        records[name] = rows
        runs[name] = dict(**receipt(path), assembly=meta["assembly"], rate=meta["rate"], p95=meta["p95"],
                          generated=sum(row["output"]["generated"] for row in rows.values()))
        if name in configs:
            thread_cpu = sorted(meta["threadCpuMs"], reverse=True)
            runs[name]["threadCpuMs"] = thread_cpu
            runs[name]["topFourCpuShare"] = sum(thread_cpu[:4]) / sum(thread_cpu)
    for name in ("release", "pair", "double"):
        if compare(records["base"], records[name], samples)["mismatches"]:
            raise ValueError("Native output changed in " + files[name].name)
    native, provenance = (records["double"], None) if linux else native_ids(pair, cycle, samples, records["double"])
    return dict(pair=pair, round=cycle, corpus=receipt(corpus), ct2=reference_identity, runs=runs,
                matchingNativePublicOutputs=len(samples), nativeIdReplay=provenance,
                singleToBatch=differences(records["single"], records["batch"], samples),
                nativeToSingle=differences(native, records["single"], samples),
                nativeToBatch=differences(native, records["batch"], samples))


def main():
    result = {}
    for platform in ("Windows", "Linux"):
        linux = platform == "Linux"
        root = BENCH / "linux" if linux else ROOT
        choices = root / ("choices.json" if linux else "formal/choices.json")
        selection = root / "batched/selection.json"
        configs = dict(single=[1, *json.loads(choices.read_bytes())["8"]],
                       batch=json.loads(selection.read_bytes())["bestBatch"]["config"])
        rounds = [round_audit(linux, pair, cycle, configs) for pair in PAIRS for cycle in range(3)]
        if any(item["ct2"] != rounds[0]["ct2"] for item in rounds):
            raise ValueError("CT2 identity changed across rounds")
        result[platform] = dict(singleSelection=receipt(choices), batchSelection=receipt(selection),
                                configs=configs, rounds=rounds)
    write(ROOT / "audit/dev-generation.json", result)


if __name__ == "__main__":
    main()
