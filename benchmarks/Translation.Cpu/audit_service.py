"""Cross-check end-to-end document assembly and client-visible HTTP responses."""
import json
from collections import Counter, defaultdict

from sacrebleu.metrics import BLEU, CHRF

from report import load, percentile, write
from run import HERE


def documents():
    sources = {}
    for pair in ("en-zh", "zh-en"):
        for line in (HERE / f"reference/data/segments.{pair}.jsonl").read_bytes().splitlines():
            item = json.loads(line)
            sources[item["id"]] = item
    baseline = load(HERE / "long/base.0.json")
    expected = {r["id"]: r["result"] for doc in baseline for r in doc["rows"]}
    assert set(expected) == set(sources) and len(sources) == 192
    results, quality, differences = [], [], []
    for path in sorted((HERE / "long").glob("*.json")) + [HERE / "validation/segments.json"]:
        split = path.stem == "segments"
        records = load(path)
        assert len(records) == 6
        for doc, original in zip(records, baseline, strict=True):
            assert doc["id"] == original["id"] and doc["complete"] and len(doc["rows"]) == 32
            assert [row["id"] for row in doc["rows"]] == [row["id"] for row in original["rows"]]
            if not split:
                assert doc["output"] == original["output"] and doc["rows"] == original["rows"]
            results.append(dict(build=path.stem, id=doc["id"], refTokens=doc["refTokens"], ms=doc["ms"],
                                cpuMs=doc["cpuMs"], peak=doc["peakWorkingSet64"], sentences=len(doc["rows"]),
                                pieces=sum(map(len, doc["chunks"])) if split else len(doc["rows"])))
        if path.stem not in ("base.0", "segments"):
            continue
        for pair in ("en-zh", "zh-en"):
            rows = [r for doc in records if doc["direction"] == pair for r in doc["rows"]]
            bleu = BLEU(tokenize="zh" if pair == "en-zh" else "13a")
            chrf = CHRF()
            actual, references = [], []
            for row in rows:
                source = sources[row["id"]]
                assert (row["paragraph"], row["sentence"]) == (source["paragraph"], source["sentence"])
                output = row["result"]["text"]
                assert output.strip() and not row["result"]["reachedTokenLimit"]
                actual.append(output)
                references.append(source["reference"])
                if output != expected[row["id"]]["text"]:
                    differences.append(dict(id=row["id"], source=source["text"], reference=source["reference"],
                                            sentence=expected[row["id"]]["text"], split=output))
            quality.append(dict(build=path.stem, pair=pair, sentences=len(rows),
                                bleu=bleu.corpus_score(actual, [references]).score,
                                chrf=chrf.corpus_score(actual, [references]).score,
                                bleuSignature=str(bleu.get_signature()), chrfSignature=str(chrf.get_signature())))
    write("validation/documents.csv", results)
    write("validation/document-quality.csv", quality)
    (HERE / "validation/split-differences.json").write_text(
        json.dumps(differences, ensure_ascii=False, indent=2), encoding="utf8")


def http():
    gold = {}
    for folder, pattern, model in (("final", "*.r0.base.json", "qingyi-mt-140m"),
                                   ("features", "*.r0.base.json", "qingyi-mt-140m"),
                                   ("matrix", "plamo.*.r0.base.json", "plamo-3-translate-0.8b"),
                                   ("http-gold", "plamo.*.r0.base.json", "plamo-3-translate-0.8b"),
                                   ("light-final", "small100.*.r0.base.json", "small100")):
        for path in sorted((HERE / folder).glob(pattern)):
            for row in load(path)["results"]:
                if row["status"] == "ok":
                    key = model, row["id"]
                    assert gold.setdefault(key, row["output"]["text"]) == row["output"]["text"]
    for mixed in sorted((HERE / "validation").glob("mixed.web-*.json")):
        for row in load(mixed)["serial"]:
            assert row["status"] == 200
            key = row["model"], row["id"]
            assert gold.setdefault(key, row["text"]) == row["text"]
    lengths = {}
    for pair in ("en-zh", "zh-en"):
        for line in (HERE / f"reference/data/dev.{pair}.jsonl").read_bytes().splitlines():
            item = json.loads(line)
            lengths[item["id"]] = (pair, item["group"], item["refTokens"])
    audit, groups = [], []
    for path in sorted((HERE / "http").glob("*.c*.r*.json")):
        raw = load(path)
        counts = Counter()
        by_length = defaultdict(list)
        for row in raw["results"]:
            source = row.get("sourceId", row["id"])
            if source in lengths:
                pair, group, tokens = lengths[source]
                by_length[(pair, group)].append((row, tokens))
            if row["status"] != 200:
                counts[str(row["status"])] += 1
                continue
            key = row["model"], row.get("sourceId", row["id"])
            if key not in gold:
                counts["unpaired"] += 1
                continue
            assert row["text"] == gold[key], (path.name, key)
            counts["same"] += 1
        audit.append(dict(file=path.name, sent=len(raw["results"]), same=counts.pop("same", 0),
                          unpaired=counts.pop("unpaired", 0), other=json.dumps(counts)))
        for (pair, group), requests in sorted(by_length.items()):
            complete = [(r, tokens) for r, tokens in requests if r["status"] == 200]
            rows = [r for r, _ in complete]
            timed = [r for r in rows if r.get("queueMs") is not None]
            groups.append(dict(file=path.name, pair=pair, group=group, count=len(requests),
                               success=len(rows), submittedRefTokens=sum(t for _, t in requests),
                               completedRefTokens=sum(t for _, t in complete),
                               paired=sum((r.get("batch") or 0) > 1 for r in rows),
                               p50=percentile([r["ms"] for r in rows], .5),
                               p95=percentile([r["ms"] for r in rows], .95),
                               queueP95=percentile([r["queueMs"] for r in timed], .95),
                               serviceP95=percentile([r["ms"] - r["queueMs"] for r in timed], .95)))
    write("validation/http-equivalence.csv", audit)
    write("validation/http-length.csv", groups)


def steady_minutes():
    rows = []
    for path in sorted((HERE / "http").glob("soak*.web-small.c64.r0.json")):
        data = load(path)
        requests = data["results"]
        rate = data["hz"]
        block = 60 * rate
        assert len(requests) == 5 * block and len(data["memory"]) == 300
        for period in range(5):
            group = requests[period * block:(period + 1) * block]
            sample = data["memory"][period * 60:(period + 1) * 60]
            ok = [r for r in group if r["status"] == 200 and r["text"].strip()]
            latency = [r["ms"] for r in ok]
            planned = [r["ms"] + r["scheduleLagMs"] for r in ok]
            rows.append(dict(file=path.name, hz=rate, minute=period + 1, sent=len(group), success=len(ok),
                             http429=sum(r["status"] == 429 for r in group),
                             http504=sum(r["status"] == 504 for r in group),
                             p95=percentile(latency, .95), scheduledP95=percentile(planned, .95),
                             queueP95=percentile([r["queueMs"] for r in ok], .95),
                             within500ms=sum(ms <= 500 for ms in latency),
                             scheduledWithin500ms=sum(ms <= 500 for ms in planned),
                             maxSampledPending=max(r["pending"] for r in sample),
                             lastWorkingSet=sample[-1]["workingSet"]))
    if rows:
        write("validation/http-minutes.csv", rows)


if __name__ == "__main__":
    documents()
    http()
    steady_minutes()
