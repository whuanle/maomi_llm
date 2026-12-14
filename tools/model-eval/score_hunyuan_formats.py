"""Score translation formats against frozen English-Chinese inputs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import sacrebleu

CORPUS = "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2"
FORMATS = ("BF16", "Q8_0", "Q4_K")


# Explicit opt-in retains the original three-format Hy-MT3 report.
MIXED = {"Hunyuan": (120020,), "Plamo": (1, 16), "IndexTranslate": (248044, 248046)}


def score(corpus, predictions, mixed_family=None):
    eos = MIXED[mixed_family or "Hunyuan"]
    count = 48
    formats = FORMATS + ("Q4_K_M",) if mixed_family else FORMATS
    raw = corpus.read_bytes()
    if sha256(raw).hexdigest() != CORPUS or sacrebleu.__version__ != "2.5.1":
        raise ValueError("Expected the frozen 56-row translation corpus and sacrebleu 2.5.1")
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    expected = {(r["id"], fmt) for r in rows for fmt in formats}
    by_key = {}
    for path in predictions:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            rec = json.loads(line)
            key = rec["id"], rec["format"]
            if key in by_key or key not in expected:
                raise ValueError(f"Unexpected or duplicate result {key}")
            ids = rec["ids"]
            if (not ids or len(ids) != rec["generated"] or len(ids) > 160 or ids[-1] not in eos
                    or any(token in eos for token in ids[:-1]) or rec["forced"] != (len(ids) == 160)
                    or (rec["forced"] and ids[-1] != eos[0])):
                raise ValueError(f"Inconsistent generation {key}")
            by_key[key] = rec
    if by_key.keys() != expected:
        raise ValueError("Missing translations")
    bleu = sacrebleu.metrics.BLEU(tokenize="zh")
    chrf = sacrebleu.metrics.CHRF(word_order=0)
    refs = [[r["reference"] for r in rows[:count]]]
    results = []
    for fmt in formats:
        actual = [by_key[r["id"], fmt] for r in rows]
        baseline = [by_key[r["id"], "BF16"] for r in rows]
        if any(a["input"] != b["input"] for a, b in zip(actual, baseline)):
            raise ValueError("Inconsistent input token counts")
        text = [r["text"] for r in actual[:count]]
        checks = [all(t in a["text"] for t in row["checks"]) for a, row in zip(actual[count:], rows[count:])]
        result = {"format": fmt, "bleu": bleu.corpus_score(text, refs).score,
                  "chrf": chrf.corpus_score(text, refs).score}
        matching = sum(a["ids"] == b["ids"] for a, b in zip(actual[:count], baseline))
        forced = sum(r["forced"] for r in actual)
        if mixed_family:
            result.update(family=mixed_family, flores_count=count, matching_ids=matching,
                          boundary_pass_8=sum(checks), forced=forced, total=len(rows))
        else:
            result.update(matching_ids_48=matching, boundary_pass_8=sum(checks), forced_56=forced)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--mixed-family", choices=MIXED, help="Score four formats for this model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = score(args.corpus, args.predictions, args.mixed_family)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
