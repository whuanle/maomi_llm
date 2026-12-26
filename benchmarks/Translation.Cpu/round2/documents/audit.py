"""Verify the 54 measured documents independently from C# and score one copy per sentence."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import psutil
from sacrebleu.metrics import BLEU, CHRF

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
PAIRS = ("en-zh", "zh-en")
POLICIES = ("sentence", "forced", "clause")
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
VARIABLE = re.compile(r"\{\{[^{}]+\}\}|\{[^{}]+\}")
BRACED_IDENTIFIER = re.compile(r"(?<!\{)\{{1,2}([A-Za-z_]\w*)\}{1,2}(?!\})")
DISTANCE = re.compile(r"\d+(?:[.,]\d+)*\s*(公里|千米|英里|kilomet(?:er|re)s?\b|km\b|miles?\b)", re.I)
PROTECTED = re.compile(
    VARIABLE.pattern + r"|[A-Z]+-\d+|(?:USD\s*)?\d+(?:[.,:/-]\d+)*(?:\s*(?:公里|英里|毫秒|"
    r"kilometres per second|miles per hour|km|ms))?")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def load(group):
    return {item["id"]: item for pair in PAIRS for item in
            read_rows(BENCH / "reference/data" / f"{group}.{pair}.jsonl")}


def write_csv(path, records):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def units(text):
    return len(text.encode("utf-16-le")) // 2


def distance_units(text):
    return Counter("mi" if label.lower().startswith(("mi", "英里")) else "km"
                   for label in DISTANCE.findall(text))


def restore_braces(source, output):
    """Offline probe only. Keep the model's words and variable positions."""
    expected = list(BRACED_IDENTIFIER.finditer(source))
    observed = list(BRACED_IDENTIFIER.finditer(output))
    unique = {match[1]: match[0] for match in expected}
    if len(unique) != len(expected) or any(not VARIABLE.fullmatch(match[0]) for match in expected):
        return output
    if Counter(unique.keys()) != Counter(match[1] for match in observed):
        return output
    return BRACED_IDENTIFIER.sub(lambda match: unique[match[1]], output)


def verify_parts(text, parts, target, policy):
    original = text.encode("utf-16-le")
    cursor = 0
    outputs, spans = [], []
    for part in parts:
        assert part["start"] == cursor and part["length"] > 0
        cursor += part["length"]
        spans.append(original[2 * part["start"]:2 * cursor].decode("utf-16-le"))
        result = part["translation"]
        assert not result["reachedTokenLimit"] and result["text"].strip()
        assert 2 < result["sourceTokenCount"] <= (512 if policy == "sentence" else 48)
        outputs.append(result["text"])
    assert cursor == units(text) and "".join(spans) == text
    if policy == "clause":
        assert PROTECTED.findall(text) == [m for span in spans for m in PROTECTED.findall(span)]
    return (" " if target == "en" else "").join(outputs), spans


def adjacent_repeat(text):
    tokens = re.findall(r"[一-鿿]|[a-zA-Z0-9]+", text.lower())
    for width in range(4, len(tokens) // 2 + 1):
        for index in range(len(tokens) - 2 * width + 1):
            if tokens[index:index+width] == tokens[index+width:index+2*width]:
                return True
    return False


def audit(folder):
    if not __debug__:
        raise RuntimeError("Run the audit with Python assertions enabled.")
    metadata = json.loads((folder / "build.json").read_bytes())
    process = psutil.Process()
    if hasattr(process, "cpu_affinity") and set(metadata["cpus"]) <= set(process.cpu_affinity()):
        process.cpu_affinity(metadata["cpus"])
    for name, digest in metadata["hashes"].items():
        if name.endswith(".jsonl"):
            path = BENCH / "reference/data" / name
            assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    sources, documents = load("segments"), load("long")
    assert len(sources) == 192 and len(documents) == 6
    warm = [item for pair in PAIRS for item in read_rows(BENCH / f"reference/data/warmup.{pair}.jsonl")[:4]]
    assert not {item["text"] for item in warm}.intersection(item["text"] for item in sources.values())
    original = {row["id"]: row["result"] for doc in json.loads((BENCH / "long/base.0.json").read_bytes())
                for row in doc["rows"]}
    forced = {row["id"]: parts for doc in json.loads((BENCH / "validation/segments.json").read_bytes())
              for row, parts in zip(doc["rows"], doc["chunks"], strict=True)}
    raw = read_rows(folder / "results.jsonl")
    measured = [item for item in raw if "round" in item]
    assert len(measured) == 54
    timings, scores, differences, checks = [], [], [], []
    texts, boundaries, replay = defaultdict(dict), defaultdict(dict), {}
    for cycle in range(3):
        previous = None
        for policy in POLICIES:
            group = [doc for doc in measured if doc["round"] == cycle and doc["policy"] == policy]
            assert all(doc["position"] == (POLICIES.index(policy) - cycle) % 3 for doc in group)
            order = [doc["id"] for doc in group]
            assert len(order) == 6 and set(order) == set(documents)
            assert previous is None or order == previous
            previous = order
            seen, pieces = set(), []
            for doc in group:
                entry = documents[doc["id"]]
                assert [s["id"] for s in doc["rows"]] == entry["segments"]
                cursor, assembled = 0, ""
                for i, row in enumerate(doc["rows"]):
                    key = row["id"]
                    source = sources[key]
                    assert source["document"] == entry["document"] and key not in seen
                    seen.add(key)
                    assert (source["paragraph"], source["sentence"]) == (row["paragraph"], row["sentence"])
                    for lang in ("source", "target"):
                        gap = "" if i == 0 else "\n\n" if row["sentence"] == 1 else " " if entry[lang] == "en" else ""
                        if lang == "source":
                            assert entry["text"].startswith(gap + source["text"], cursor)
                            cursor += len(gap)
                            assert units(entry["text"][:cursor]) == row["start"]
                            cursor += len(source["text"])
                        else:
                            assembled += gap
                    parts = row["parts"]
                    pieces.extend(parts)
                    output, spans = verify_parts(source["text"], parts, entry["target"], policy)
                    if policy == "sentence":
                        assert len(parts) == 1 and parts[0]["translation"] == original[key]
                    if policy == "forced":
                        assert parts == forced[key]
                    assert texts[policy].setdefault(key, output) == output
                    assert boundaries[policy].setdefault(key, spans) == spans
                    assert replay.setdefault((policy, key), parts) == parts
                    assembled += output
                assert cursor == len(entry["text"]) and assembled == doc["output"]
            assert seen == sources.keys()
            timings.append(dict(round=cycle, policy=policy, position=group[0]["position"],
                                ms=sum(d["ms"] for d in group), cpuMs=sum(d["cpuMs"] for d in group),
                                bytes=sum(d["allocated"] for d in group), pieces=len(pieces),
                                sourceTokens=sum(p["translation"]["sourceTokenCount"] for p in pieces),
                                generated=sum(p["translation"]["generatedTokenCount"] for p in pieces),
                                maxInput=max(p["translation"]["sourceTokenCount"] for p in pieces)))
    for pair in PAIRS:
        keys = [key for key in sources if key.endswith(pair)]
        assert len(keys) == 96
        for policy in POLICIES:
            bleu, chrf = BLEU(tokenize="zh" if pair == "en-zh" else "13a"), CHRF()
            actual = [texts[policy][key] for key in keys]
            references = [sources[key]["reference"] for key in keys]
            scores.append(dict(pair=pair, policy=policy,
                               bleu=bleu.corpus_score(actual, [references]).score,
                               chrf=chrf.corpus_score(actual, [references]).score,
                               changed=sum(texts[policy][key] != texts["sentence"][key] for key in keys),
                               digitMismatch=sum(Counter(NUMBER.findall(sources[key]["text"])) !=
                                                 Counter(NUMBER.findall(texts[policy][key])) for key in keys),
                               distanceMismatch=sum(distance_units(sources[key]["text"]) !=
                                                    distance_units(texts[policy][key]) for key in keys),
                               repeated=sum(map(adjacent_repeat, actual)),
                               bleuSignature=str(bleu.get_signature()), chrfSignature=str(chrf.get_signature())))
        for key in keys:
            if any(len(boundaries[p][key]) > 1 for p in POLICIES):
                differences.append(dict(id=key, reference=sources[key]["reference"],
                                        forced=boundaries["forced"][key], clause=boundaries["clause"][key],
                                        output={p: texts[p][key] for p in POLICIES}))
    for probe in raw:
        if "round" in probe:
            continue
        source, policy = probe["text"], probe["policy"]
        output, spans = verify_parts(source, probe["parts"], probe["target"], policy)
        restored = restore_braces(source, output)
        checks.append(dict(policy=policy, spans=spans, output=output,
                           protectedSplit=PROTECTED.findall(source) != [m for s in spans for m in PROTECTED.findall(s)],
                           variablesExact=Counter(VARIABLE.findall(source)) == Counter(VARIABLE.findall(output)),
                           restored=restored if restored != output else None,
                           afterRestore=Counter(VARIABLE.findall(source)) == Counter(VARIABLE.findall(restored)),
                           digitsExact=Counter(NUMBER.findall(source)) == Counter(NUMBER.findall(output))))
    assert Counter(row["policy"] for row in checks) == {p: 4 for p in POLICIES}
    write_csv(folder / "quality.csv", scores)
    write_csv(folder / "timings.csv", timings)
    for name, rows in (("differences", differences), ("probes", checks)):
        (folder / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"Verified {len(measured)} documents and {len(checks)} probes.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
