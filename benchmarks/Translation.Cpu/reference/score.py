"""Audit C# Runner and CT2 reports by stable item ID, including unsuccessful requests."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import unicodedata

from sacrebleu.metrics import BLEU, CHRF

from corpus import SEED, digest


def index_report(path, manifest, cycle=None):
    report = json.loads(path.read_bytes())
    rows = report["results"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    if len(rows) != len(manifest) or report["summary"]["count"] != len(rows):
        raise ValueError(f"Expected {len(manifest)} predictions in {path}, got {len(rows)}")
    if cycle is not None:
        order = list(manifest)
        random.Random(SEED + cycle).shuffle(order)
        if [row["id"] for row in rows] != order:
            raise ValueError(f"Round order mismatch in {path}")
    result = {}
    for row in rows:
        sample = manifest[row["id"]]
        if (any(row[k] != sample[k] for k in ["source", "target", "group"])
                or row["chars"] != len(sample["text"])):
            raise ValueError("Manifest mismatch for " + row["id"])
        output = row["output"] or {}
        if row["status"] == "ok" and (not output["text"].strip() or output["limit"]):
            raise ValueError("Incomplete output classified as successful")
        if row["ms"] < row["queueMs"] or row["queueMs"] < 0 or not math.isfinite(row["ms"]):
            raise ValueError("Invalid latency")
        result[row["id"]] = row
    if report["summary"]["success"] != sum(r["status"] == "ok" for r in rows):
        raise ValueError("Success count mismatch")
    return result


def compare(left, right, manifest):
    mismatches = []
    counts = Counter()
    for identifier in manifest:
        a, b = left[identifier], right[identifier]
        before, after = a["output"] or {}, b["output"] or {}
        diff = [k for k in ["text", "sourceTokens", "inputTokens", "generated", "limit"]
                if before.get(k) != after.get(k)]
        if a["status"] != b["status"]:
            diff.append("status")
        first = None
        for field in ["ids", "sourceIds"]:
            one, two = before.get(field), after.get(field)
            if one is None or two is None:
                counts["unavailable_" + field] += 1
                continue
            if one != two:
                diff.append(field)
                pos = next((i for i, pair in enumerate(zip(one, two)) if pair[0] != pair[1]),
                           min(len(one), len(two)))
                if field == "ids":
                    first = dict(position=pos, before=one[pos:pos+1], after=two[pos:pos+1])
        if diff:
            counts.update(diff)
            mismatches.append(dict(id=identifier, fields=diff, firstOutputTokenDifference=first,
                                   before=before.get("text"), after=after.get("text")))
    return dict(differences=counts, matchingRows=len(manifest)-len(mismatches), mismatches=mismatches)


def score(path, rows, manifest, target):
    bleu = BLEU(tokenize={"zh": "zh", "ja": "ja-mecab", "en": "13a", "fr": "13a"}[target])
    chrf = CHRF(word_order=0)
    hyps, refs = [], []
    missing = {}
    failures = {}
    flags = {}
    for identifier, sample in manifest.items():
        row = rows[identifier]
        output = row["output"] or {}
        if row["status"] != "ok":
            failures[identifier] = row["status"]
        text = output.get("text", "")
        # A truncated hypothesis receives an empty translation in the strict corpus score.
        hyps.append(text if row["status"] == "ok" else "")
        refs.append(sample["reference"])
        lost = [part for part in sample.get("checks", []) if part not in text]
        if lost:
            missing[identifier] = lost
        issues = []
        norm = unicodedata.normalize("NFKC", text)
        src_digits = Counter(re.findall(r"\d+", unicodedata.normalize("NFKC", sample["text"])))
        if src_digits - Counter(re.findall(r"\d+", norm)):
            issues.append("digits")
        if re.search(r"(.{8,})\1\1", text):
            issues.append("repeatedSubstring")
        if len(text) > 10 and target == "zh" and not re.search(r"[\u3400-\u9fff]", text):
            issues.append("missingHan")
        if len(text) > 10 and target in ["en", "fr"] and not re.search("[A-Za-z]", text):
            issues.append("missingLatin")
        if issues:
            flags[identifier] = issues
    if not all(refs):
        raise ValueError("Quality metrics require a nonempty reference for every row")
    return dict(report=path.name, sha256=digest(path), count=len(rows), success=len(rows)-len(failures),
                status=Counter(r["status"] for r in rows.values()), failures=failures,
                bleu=bleu.corpus_score(hyps, [refs]).score, chrf=chrf.corpus_score(hyps, [refs]).score,
                bleuSignature=str(bleu.get_signature()), chrfSignature=str(chrf.get_signature()),
                missingLiterals=missing, reviewFlags=flags)


def audit(corpus, reports, cycle=None):
    samples = [json.loads(line) for line in corpus.read_text(encoding="utf8").split("\n") if line]
    manifest = {r["id"]: r for r in samples}
    if len(manifest) != len(samples) or len({r["target"] for r in samples}) != 1:
        raise ValueError("Expected unique sentence IDs in a single target language")
    scores = []
    comparisons = []
    for i, path in enumerate(reports):
        rows = index_report(path, manifest, cycle)
        scores.append(score(path, rows, manifest, samples[0]["target"]))
        if i == 0:
            base = rows
        else:
            changes = compare(base, rows, manifest)
            newly_missing = {k: sorted(set(v) - set(scores[0]["missingLiterals"].get(k, [])))
                             for k, v in scores[-1]["missingLiterals"].items()}
            comparisons.append(dict(report=path.name, newMissingLiterals={k: v for k, v in newly_missing.items() if v},
                                    **changes))
    return dict(corpus=corpus.name, corpusSha256=digest(corpus), scores=scores, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round", type=int)
    options = parser.parse_args()
    report = audit(options.corpus, options.reports, options.round)
    options.out.parent.mkdir(exist_ok=True, parents=True)
    options.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    for item in report["scores"]:
        print(item["report"], item["count"], item["success"], item["bleu"], item["chrf"])
    for item in report["comparisons"]:
        print(item["report"], item["matchingRows"], item["differences"])
