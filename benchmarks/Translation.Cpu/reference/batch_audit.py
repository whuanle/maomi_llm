"""Reconcile all submitted CT2 batches, scores, latencies, and token differences against single-row calls."""
import argparse
from collections import defaultdict
import json

from batch_ct2 import OUTPUT, ROOT
from corpus import digest
from score import compare, index_report, score
from summarize import manifest, percentile, stats, verify_metrics, verify_tokenizer, write


def check_diagnostic_threads():
    checks = []
    files = [*(OUTPUT / "diagnostic/dev").glob("*.batch8.w1x2.r0.json"),
             *(OUTPUT / "devtest").glob("*.batch8.w1x2.r0.json")]
    for path in sorted(files):
        split = path.parent.name
        standard = OUTPUT / split / path.name.replace("w1x2", "w1x4")
        if not standard.exists() and split == "devtest":
            continue
        meta = json.loads(path.read_bytes())["summary"]
        reference = json.loads(standard.read_bytes())["summary"]
        if (meta["affinity"], meta["intra"], reference["affinity"], reference["intra"]) != (196608, 2, 85, 4):
            raise ValueError("Expected Windows CT2 two-thread and four-thread runs")
        check_same_inputs(meta, reference)
        samples = manifest(ROOT / "data" / meta["input"])
        before = index_report(standard, samples, 0)
        after = index_report(path, samples, 0)
        verify_calls(path, meta, after)
        same_members = [sorted(c) for c in reference["calls"]] == [sorted(c) for c in meta["calls"]]
        checks.append(dict(split=split, standard=standard.name, diagnostic=path.name, sameBatchMembers=same_members,
                           standardHash=digest(standard), diagnosticHash=digest(path),
                           **compare(before, after, samples)))
    if checks:
        write(OUTPUT / "diagnostic/threads.json", checks)


def check_same_inputs(first, second):
    for field in ("hashes", "options", "inputSha256", "computeType", "beam", "seed", "batchSize", "workers"):
        if first[field] != second[field]:
            raise ValueError(f"CT2 batch reports disagree on {field}")


def verify_calls(path, meta, rows):
    if meta["workers"] * meta["intra"] > meta["affinity"].bit_count():
        raise ValueError("Worker count exceeds the CPU budget")
    seen = set()
    for i, batch in enumerate(meta["calls"]):
        expected = min(meta["batchSize"], len(rows) - len(seen))
        if len(batch) != expected or set(batch) & seen:
            raise ValueError("Duplicate or partial CT2 call in " + path.name)
        for identifier in batch:
            output = rows[identifier]["output"]
            if output and output["batch"] != i:
                raise ValueError("Wrong CT2 call assignment")
        seen.update(batch)
    if seen != set(rows):
        raise ValueError("Missing or duplicated requests")


def marian_batches(directory, samples, cycle, reference, affinity):
    checks = {}
    for version in ("base", "marian-batch"):
        path = directory / f"marian-f32.en-zh.dev100.b2.c8.w8.r{cycle}.{version}.json"
        meta = json.loads(path.read_bytes())["summary"]
        if (meta["affinity"], meta["clients"], meta["workers"], meta["cores"], meta["family"]) != (
                affinity, 8, 8, 4, "marian"):
            raise ValueError("Unexpected Marian settings in " + path.name)
        if version == "marian-batch" and (max(meta["permitPeaks"]) > 4 or meta["remainingBudget"] != 0):
            raise ValueError("Marian CPU or memory budget violation in " + path.name)
        rows = index_report(path, samples, cycle)
        verify_tokenizer("marian", rows)
        verify_metrics(meta, [r for r in rows.values() if r["status"] == "ok"])
        result = compare(rows, reference, samples)
        if result["mismatches"] or result["differences"].get("unavailable_ids"):
            raise ValueError("Marian output differs from CT2 F32 in " + path.name)
        checks[version] = dict(report=path.name, sha256=digest(path), assembly=meta["assembly"],
                               rate=meta["rate"], p95=meta["p95"], **result)
    return checks


def audit(path, folder, linux):
    meta = json.loads(path.read_bytes())["summary"]
    split, pair, _ = meta["input"].split(".")
    cycle = meta["round"]
    corpus = ROOT / "data" / meta["input"]
    samples = manifest(corpus)
    rows = index_report(path, samples, cycle)
    if digest(corpus) != meta["inputSha256"] or meta["clients"] != 8:
        raise ValueError("Corpus or concurrency mismatch")
    diagnostic = split == "devtest" and not linux and meta["affinity"] == 196608
    if not diagnostic and meta["affinity"] != (15 if linux else 85):
        raise ValueError("Unexpected CPU affinity")
    verify_calls(path, meta, rows)
    family = meta["family"]
    if family == "qingyi":
        directory = {"tune": "formal/tune", "dev": "formal/fifo", "devtest": "acceptance"}[split]
        previous = ROOT / directory / f"ct2.{split}.{pair}.b2.w4x1.c8.r{cycle}.json"
        if linux:
            previous = folder.parent / split / previous.name
    else:
        if linux:
            directory = folder.parent / ("light-tune" if split == "tune" else "light")
        else:
            directory = ROOT / "formal" / ("converted-tune" if split == "tune" else "converted")
        previous = directory / f"{family}.float32.{split}.{pair}.{len(samples)}.w4x1.c8.r{cycle}.json"
        if split == "dev":
            verify_tokenizer(family, rows)
    previous_meta = json.loads(previous.read_bytes())["summary"]
    identity = ["hashes", "assembly"] if family == "qingyi" else ["source"]
    for key in (*identity, "options", "computeType", "beam", "inputSha256", "ct2", "spm"):
        if meta[key] != previous_meta[key]:
            raise ValueError(f"Different {key} in {previous.name} and {path.name}")
    baseline = index_report(previous, samples, cycle)
    ok = [row for row in rows.values() if row["status"] == "ok"]
    verify_metrics(meta, ok)
    quality = score(path, rows, samples, pair.split("-")[1])
    metrics = {k: meta[k] for k in ["rate", "p50", "p95", "p99", "busyCores", "peak", "tokensPerSecond"]}
    metrics.update(queueP95=percentile([row["queueMs"] for row in ok], .95),
                   serviceP95=percentile([row["ms"] - row["queueMs"] for row in ok], .95),
                   cpuMsPerRequest=meta["cpuMs"]/len(samples), bleu=quality["bleu"], chrf=quality["chrf"])
    reference_name = previous.relative_to(folder.parent if linux else ROOT).as_posix()
    record = dict(path=path.relative_to(folder).as_posix(), pair=pair, split=split, round=cycle,
                  layout=[meta["batchSize"], meta["workers"], meta["intra"]], calls=len(meta["calls"]),
                  affinity=meta["affinity"], diagnosticOnly=diagnostic,
                  singleRowReference=reference_name, referenceHash=digest(previous),
                  comparison=compare(baseline, rows, samples), quality=quality, metrics=metrics)
    if family != "qingyi" and split == "dev":
        model = "marian-f32" if family == "marian" else family
        directory = folder.parent / "light" if linux else ROOT.parent / "light-final"
        if (directory / previous.name).exists():
            paired = directory / previous.name
            if compare(baseline, index_report(paired, samples, cycle), samples)["mismatches"]:
                raise ValueError("Single-row generation changed in " + paired.name)
            record["pairedSingleHash"] = digest(paired)
        native = directory / f"{model}.{pair}.dev100.b2.c8.w4.r{cycle}.release.json"
        if native.exists():
            record["nativeRelease"] = dict(path=native.name, sha256=digest(native),
                                           **compare(index_report(native, samples, cycle), rows, samples))
        batch_dir = directory.parent / "marian-batched"
        if family == "marian" and batch_dir.is_dir() and any(batch_dir.glob(f"*.c8.w8.r{cycle}.marian-batch.json")):
            record["nativeEightWorkers"] = marian_batches(batch_dir, samples, cycle, rows, meta["affinity"])
    if split == "devtest" and not linux:
        native = ROOT / "acceptance" / f"replay.devtest.{pair}.v5.json"
        record["nativeReplay"] = dict(path=native.name, sha256=digest(native),
                                      **compare(index_report(native, samples, cycle), rows, samples))
    if split == "devtest" and linux:
        native = folder.parent / split / f"qingyi.{pair}.devtest{len(samples)}.b2.c8.w4.r{cycle}.release.json"
        if native.exists():
            record["nativeRelease"] = dict(path=native.name, sha256=digest(native),
                                           **compare(index_report(native, samples, cycle), rows, samples))
        for intra, key in [(2, "windowsDiagnostic"), (4, "windowsFourThreads")]:
            other = OUTPUT / split / f"{pair}.batch8.w1x{intra}.r{cycle}.json"
            if meta["batchSize"] != 8 or not other.exists():
                continue
            windows = json.loads(other.read_bytes())["summary"]
            check_same_inputs(windows, meta)
            same = [sorted(c) for c in windows["calls"]] == [sorted(c) for c in meta["calls"]]
            record[key] = dict(path=other.name, sha256=digest(other), sameBatchMembers=same,
                               **compare(index_report(other, samples, cycle), rows, samples))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--linux", action="store_true")
    parser.add_argument("--converted", action="store_true")
    args = parser.parse_args()
    root = ROOT.parent / "linux" if args.linux else ROOT
    folder = root / ("converted-batched" if args.converted else "batched")
    groups = defaultdict(list)
    for path in sorted(folder.glob("*/*.batch*.json")):
        record = audit(path, folder, args.linux)
        groups[path.stem.rsplit(".r", 1)[0] + "." + record["split"]].append(record)
    result = {}
    for name, runs in groups.items():
        metrics = {key: stats([row["metrics"][key] for row in runs]) for key in runs[0]["metrics"]}
        result[name] = dict(metrics=metrics, rounds=runs)
        if runs[0]["split"] != "tune":
            print(name, [r["quality"]["success"] for r in runs],
                  [r["comparison"]["differences"] for r in runs],
                  [round(metrics[key]["median"], 4) for key in ("rate", "p95", "queueP95", "bleu", "chrf")])
    if not result:
        raise FileNotFoundError(folder)
    if folder == OUTPUT:
        check_diagnostic_threads()
    destination = ROOT / "audit" / f"linux-{folder.name}.json" if args.linux else folder / "audit.json"
    write(destination, result)
