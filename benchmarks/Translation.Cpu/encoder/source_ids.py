"""Audit source IDs from native tokenizer-only builds against publisher and CT2 IDs."""
from pathlib import Path
import argparse
import hashlib
import json
import struct

here = Path(__file__).resolve().parent
reference = here.parent / "reference"
parser = argparse.ArgumentParser()
parser.add_argument("work", type=Path)
parser.add_argument("--devtest", action="store_true", help="Audit complete en-zh and zh-en published tokenizer traces")
args = parser.parse_args()


def publisher_changes(expected, inputs):
    mismatches = []
    for row in expected:
        key = row["id"]
        ids = inputs[key]
        sha = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
        if sha != row["inputIdsSha256"] or len(ids) != row["input"]:
            mismatches.append(dict(id=key, native=ids, expected=row))
    return mismatches


report = {}
for model in ("marian", "small100", "m2m100"):
    paths = [args.work / ("source-" + version) / (model + ".json") for version in ("base", "check")]
    raw, optimized = [json.loads(p.read_bytes()) for p in paths]
    if model == "marian":
        for p in paths:
            for variant in ("marian-f32", "marian-q8_0"):
                if p.with_name(variant + ".json").read_bytes() != p.read_bytes():
                    raise ValueError(f"Source IDs differ for {variant} in {p.parent.name}")
    if model == "small100":
        for p in paths:
            other = p.with_name("small100-export.json")
            if raw != json.loads(other.read_bytes()):
                raise ValueError("SMALL-100 export and original source IDs differ")
    if raw != optimized:
        raise ValueError(f"Native input IDs changed for {model}")
    expected = [json.loads(line) for line in (reference / "lengths" / f"{model}.jsonl").read_bytes().splitlines()]
    mismatches = publisher_changes(expected, raw)
    converted = reference / "formal" / "converted" / f"{model}.float32.dev.en-zh.100.w4x1.c8.r0.json"
    ct_rows = json.loads(converted.read_bytes())["results"]
    ct_mismatch = [dict(id=r["id"], native=raw[r["id"]], ct2=r["output"]["sourceIds"])
                   for r in ct_rows if raw[r["id"]] != r["output"]["sourceIds"]]
    smoke = {}
    for directory in ("upstream", "converted"):
        business_rows = []
        for file in sorted((reference / directory).glob(f"{model}.*business*.json")):
            business_rows.extend(json.loads(file.read_bytes())["results"])
        if len(business_rows) != (20 if model == "marian" else 4):
            raise ValueError("Incomplete business reference set for " + model)
        changes = [r["id"] for r in business_rows if raw[r["id"]] != r["output"]["sourceIds"]]
        smoke[directory] = dict(count=len(business_rows), mismatches=changes)
    layouts = {p.parent.name: json.loads(p.with_suffix(".layout.json").read_bytes()) for p in paths}
    if model == "small100":
        for p in paths:
            export_layout = json.loads(p.with_name("small100-export.layout.json").read_bytes())
            if layouts[p.parent.name] != export_layout:
                raise ValueError("SMALL-100 export and original packed layouts differ")
    report[model] = dict(nativeRows=len(raw), layouts=layouts, nativeSha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                         publisherRows=len(expected), publisherMismatches=mismatches,
                         ct2Rows=len(ct_rows), ct2Mismatches=ct_mismatch, business=smoke)
    if model == "marian":
        report[model]["matchingLayouts"] = ["marian-f16", "marian-f32", "marian-q8_0"]
    directions = ("en-zh",) if model == "marian" else ("en-zh", "zh-en")
    for direction in directions if args.devtest else ():
        filename = f"{model}.jsonl" if direction == "en-zh" else f"{model}.zh-en.jsonl"
        source = reference / "lengths/devtest" / filename
        published = [json.loads(line) for line in source.read_bytes().splitlines()]
        manifest = reference / f"data/devtest.{direction}.jsonl"
        expected_ids = {json.loads(line)["id"] for line in manifest.read_bytes().splitlines()}
        if len(published) != 1012 or {item["id"] for item in published} != expected_ids:
            raise ValueError("Unexpected publisher sample IDs for " + model)
        changes = publisher_changes(published, raw)
        if changes:
            raise ValueError(f"Published tokenizer mismatch: {changes[0]}")
        report[model].setdefault("publisherDevtest", {})[direction] = dict(
            count=len(published), mismatches=changes,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        print(model, len(published), direction, "devtest tokenizer matches")
    print(model, len(raw), "native pairs,", len(mismatches), "publisher mismatches,", len(ct_mismatch), "CT2 mismatches")
    if len(ct_rows) != 100 or len(expected) != (100 if model == "marian" else 1000):
        raise ValueError("Unexpected reference sample count")
(here / "source-ids.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
