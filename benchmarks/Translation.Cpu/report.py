"""Recompute success rates and per-round latency distributions from raw responses."""
import csv
import json
import math
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median

from run import HERE


def percentile(series, fraction):
    if not series:
        return None
    if fraction == .5:
        return median(series)
    return sorted(series)[math.ceil(len(series) * fraction) - 1]


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_bytes())


@cache
def source_lengths():
    lengths = {}
    for split in ("dev", "business", "invalid", "context"):
        for pair in ("en-zh", "zh-en"):
            for line in (HERE / f"reference/data/{split}.{pair}.jsonl").read_bytes().splitlines():
                item = json.loads(line)
                lengths[item["id"]] = len(item["text"])
    return lengths


def summarize(path):
    raw = load(path)
    meta = raw.get("summary", raw)
    rows = raw["results"]
    ok = [r for r in rows if r["status"] in (200, "ok") and
          (r.get("text") or (r.get("output") or {}).get("text", "")).strip()]
    assert meta["success"] == len(ok), path
    assert len(set(r["id"] for r in rows)) == len(rows), path
    elapsed = meta["seconds"]
    assert abs(len(ok) / elapsed - meta["rate"]) < .0001, path
    service = [max(0, r["ms"] - r["queueMs"]) for r in ok if r.get("queueMs") is not None]
    waits = [r["queueMs"] for r in ok if r.get("queueMs") is not None]
    times = [r["ms"] for r in ok]
    lengths = [r["chars"] if "chars" in r else source_lengths().get(r.get("sourceId", r["id"])) for r in ok]
    generated = [(r.get("output") or {}).get("generated") for r in ok]
    batch_counts = Counter((r.get("output") or {}).get("batch") for r in rows)
    sizes = [r.get("size", r.get("batch")) for r in ok]
    if "batchSize" in meta:
        sizes = [batch_counts[r["output"]["batch"]] for r in ok]
    metadata = meta.get("metadata", {})
    return dict(file=path.relative_to(HERE).as_posix(), clients=meta["clients"], sent=len(rows),
                success=len(ok), seconds=elapsed, rate=len(ok) / elapsed,
                perSecondWithin500ms=sum(t <= 500 for t in times) / elapsed,
                perSecondWithin2s=sum(t <= 2000 for t in times) / elapsed,
                charsPerSecond=sum(lengths) / elapsed if None not in lengths else None,
                tokensPerSecond=sum(generated) / elapsed if generated and None not in generated else None,
                p50=percentile(times, .5), p95=percentile(times, .95), p99=percentile(times, .99),
                queueP95=percentile(waits, .95), serviceP95=percentile(service, .95),
                cpuMsPerSuccess=meta["cpuMs"]/len(ok) if ok else None,
                cores=meta["cpuMs"]/elapsed/1000, loadMs=meta.get("loadMs", metadata.get("loadMs")), firstMs=meta.get("firstMs"),
                loaded=meta.get("loaded"), peak=meta["peak"], rss=meta.get("rss"),
                controlled=meta.get("budgetPeak"), reserved=metadata.get("reserved"), allocated=meta.get("allocatedBytes"),
                batchSizes=json.dumps(Counter(size for size in sizes if size)),
                status=json.dumps(Counter(r["status"] for r in rows), ensure_ascii=False))


def native_checks(paths):
    outputs = {}
    for path in paths:
        name = path.name.split(".")
        if name[-2] != "base":
            continue
        key = ("linux" in path.parts, *name[:4])
        if key not in outputs:
            outputs[key] = path, {r["id"]: (r["output"], r["status"]) for r in load(path)["results"]}
    checked = []
    for path in paths:
        name = path.name.split(".")
        key = ("linux" in path.parts, *name[:4])
        if key not in outputs:
            continue
        source, expected = outputs[key]
        rows = load(path)["results"]
        assert set(expected) == {r["id"] for r in rows}, path
        diff = []
        for row in rows:
            original, status = expected[row["id"]]
            output = row["output"]
            if output and "sourceIds" in output:
                output = {k: v for k, v in output.items() if k != "sourceIds"}
            if (output, row["status"]) != (original, status):
                diff.append(row["id"])
        checked.append(dict(file=path.relative_to(HERE).as_posix(), baseline=source.relative_to(HERE).as_posix(),
                            rows=len(rows), differences=len(diff), ids=" ".join(diff)))
    write("equivalence.csv", checked)


def stages():
    rows = []
    for path in sorted((HERE / "trace").glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        for r in records:
            times = r["ms"]
            other = times["total"] - sum(times.get(key, 0) for key in ("encode", "first", "decode", "detokenize", "search"))
            rows.append(dict(variant=path.stem, id=r["id"], source=len(r["Source"]), generated=len(r["Ids"]),
                             **{k: times.get(k, 0) for k in ("encode", "first", "decode", "detokenize",
                                                             "search", "project", "vocab", "total")}, other=other))
    write("stages.csv", rows)


def streams():
    rows = []
    for path in sorted((HERE / "stream").glob("*.json")):
        for r in load(path):
            if r["split"] == "warmup":
                continue
            times = r["times"]
            rows.append(dict(model=path.stem, id=r["id"], progress=r["progress"], delayMs=r["delay"],
                             firstIdMs=times[0] if times else None, lastIdMs=times[-1] if times else None,
                             tokenCount=len(times), generated=len(r["ids"]), exact=r["exact"],
                             displayMs=r["displayMs"], text=r["text"]))
    if rows:
        write("stream.csv", rows)


def stratify(paths):
    stats = []
    for path in paths:
        raw = load(path)
        if "summary" not in raw or len(raw["results"]) != 100:
            continue
        by_group = defaultdict(list)
        for row in raw["results"]:
            if row.get("group") in ("q1", "q2", "q3", "q4", "q5"):
                by_group[row["group"]].append(row)
        if not by_group:
            continue
        assert len(by_group) == 5 and all(len(rows) == 20 for rows in by_group.values()), path
        for group, requests in sorted(by_group.items()):
            rows = [r for r in requests if r["status"] == "ok"]
            inputs = [r["output"]["inputTokens"] for r in rows]
            outputs = [r["output"]["generated"] for r in rows]
            stats.append(dict(file=path.relative_to(HERE).as_posix(), group=group, sent=len(requests),
                              success=len(rows), inputTokens=sum(inputs), outputTokens=sum(outputs),
                              p50=percentile([r["ms"] for r in rows], .5),
                              p95=percentile([r["ms"] for r in rows], .95),
                              queueP95=percentile([r["queueMs"] for r in rows], .95),
                              serviceP95=percentile([r["ms"] - r["queueMs"] for r in rows], .95)))
    write("lengths.csv", stats)


def main():
    native = []
    for folder in ("fifo", "scale", "single", "default", "greedy", "matrix", "features", "acceptance", "replicas", "paired", "threshold", "threshold-confirmed", "light-final", "marian-batched"):
        native += sorted(p for p in (HERE / folder).glob("*.json") if ".float32." not in p.name)
    native += sorted((HERE / "final").glob("qingyi.*.json"))
    native += sorted((HERE / "quiet").glob("qingyi.*.json"))
    references = sorted((HERE / "final").glob("ct2.*.json"))
    references += sorted((HERE / "light-final").glob("*.float32.*.json"))
    for folder in ("dev", "devtest", "light", "partition", "paired", "marian-batched", "threshold"):
        for path in sorted((HERE / "linux" / folder).glob("*.json")):
            if path.name.startswith("ct2.") or ".float32." in path.name:
                references.append(path)
            else:
                native.append(path)
    for folder, pattern in (("reference/formal/dev", "*.b2.*.c1.*.json"),
                            ("reference/formal/fifo", "*.b2.*.json"),
                            ("reference/formal/converted", "*.json"),
                            ("reference/hf-results", "*.dev.en-zh.100.batch8.json"),
                            ("reference/converted-batched/dev", "*.json"),
                            ("linux/converted-batched/dev", "*.json"),
                            ("reference/batched/dev", "*.json"), ("linux/batched/dev", "*.json"),
                            ("quiet/dev", "*.json"), ("quiet", "*.batch*.json"),
                            ("quiet", "ct2.*.json"),
                            ("decoder/results/batch", "*.batch3*.json"), ("http", "*.c*.r*.json"),
                            ("activation", "*.json")):
        references += sorted((HERE / folder).glob(pattern))
    # Some earlier CT2 runs live in shared folders. Each recorded run must count once.
    paths = list(dict.fromkeys(native + references))
    rows = [summarize(p) for p in paths]
    write("rounds.csv", rows)
    native_checks(native)
    stages()
    streams()
    grouped = defaultdict(list)
    for r in rows:
        path = r["file"]
        parts = path.split(".")
        group = ".".join(p for p in parts if not (p.startswith("r") and p[1:].isdigit()))
        grouped[group].append(r)
    aggregate = []
    for key, group in sorted(grouped.items()):
        row = dict(series=key, rounds=len(group), sent=sum(r["sent"] for r in group), success=sum(r["success"] for r in group))
        for metric in ("rate", "p50", "p95", "p99", "serviceP95", "queueP95", "cores", "cpuMsPerSuccess",
                       "loadMs", "firstMs", "loaded", "rss", "controlled", "reserved", "allocated",
                       "peak", "tokensPerSecond", "charsPerSecond", "perSecondWithin500ms", "perSecondWithin2s"):
            nums = [r[metric] for r in group if r[metric] is not None]
            row[metric] = median(nums) if nums else None
            if metric in ("rate", "p95"):
                row[metric + "Min"] = min(nums, default=None)
                row[metric + "Max"] = max(nums, default=None)
        aggregate.append(row)
    write("summary.csv", aggregate)
    stratify(paths)


if __name__ == "__main__":
    main()
