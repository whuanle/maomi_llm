"""Compare all paired runs with replayed native input IDs and the matched CT2 F32 run."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "reference"
FORMAL = HERE.parent / "light-final"
sys.path.insert(0, str(DATA))
from corpus import digest
from score import compare, index_report, score


def replay(path, manifest, cycle, ids, mask=85):
    rows = index_report(path, manifest, cycle)
    meta = json.loads(path.read_bytes())["summary"]
    if (meta["affinity"], meta["clients"], meta["workers"]) != (mask, 8, 4):
        raise ValueError("Unexpected resources in " + path.name)
    for key, row in rows.items():
        output = row["output"]
        if len(ids[key]) != output["inputTokens"] or len(output["ids"]) != output["generated"]:
            raise ValueError(f"Token count mismatch for {key} in {path.name}")
        if meta.get("engine") == "CTranslate2" and output.get("sourceIds") != ids[key]:
            raise ValueError(f"CT2 and replayed inputs differ for {key} in {path.name}")
        output.setdefault("sourceIds", ids[key])
    return rows


def audit_model(layout, work, manifest, include_linux=False):
    family = layout.split("-")[0]
    source = "marian" if layout == "marian-f16" else layout
    inputs = [work / ("source-" + tag) / (source + ".json") for tag in ("base", "check")]
    base_ids, after_ids = [json.loads(path.read_bytes()) for path in inputs]
    if base_ids != after_ids:
        raise ValueError("Native tokenizer changed for " + layout)
    result = dict(sourceSha256=[digest(path) for path in inputs], rounds=[])
    canonical = None
    for cycle in range(3):
        prefix = f"{layout}.en-zh.dev100.b2.c8.w4.r{cycle}"
        base_path = FORMAL / (prefix + ".base.json")
        release_path = FORMAL / (prefix + ".release.json")
        ct2_path = FORMAL / f"{family}.float32.dev.en-zh.100.w4x1.c8.r{cycle}.json"
        baseline = replay(base_path, manifest, cycle, base_ids)
        current = replay(release_path, manifest, cycle, after_ids)
        reference = replay(ct2_path, manifest, cycle, after_ids)
        native = compare(baseline, current, manifest)
        if native["mismatches"]:
            raise ValueError(f"Native generation changed for {prefix}: {native['mismatches'][0]}")
        if canonical is None:
            canonical = current
            result["nativeScore"] = score(release_path, current, manifest, "zh")
            result["ct2Score"] = score(ct2_path, reference, manifest, "zh")
            result["nativeVsCT2"] = compare(current, reference, manifest)
        elif compare(canonical, current, manifest)["mismatches"]:
            raise ValueError("Generation changed across shuffled runs for " + prefix)
        converted = compare(current, reference, manifest)
        if converted != result["nativeVsCT2"]:
            raise ValueError("CT2 comparison changed for " + prefix)
        record = dict(cycle=cycle, nativeMatches=native["matchingRows"],
                      ct2Matches=converted["matchingRows"], inputMatches=len(manifest),
                      sha256={path.name: digest(path) for path in (base_path, release_path, ct2_path)})
        if include_linux:
            linux_path = HERE.parent / "linux/light" / ct2_path.name
            linux = replay(linux_path, manifest, cycle, after_ids, mask=15)
            if compare(reference, linux, manifest)["mismatches"]:
                raise ValueError("CT2 generation changed across hosts for " + prefix)
            record["linuxCT2Sha256"] = digest(linux_path)
            record["linuxCT2MatchesWindowsCT2"] = len(manifest)
        result["rounds"].append(record)
    return result


def scale_checks(layout, manifest):
    root = HERE.parent
    base = FORMAL / f"{layout}.en-zh.dev100.b2.c8.w4.r0.base.json"
    canonical = index_report(base, manifest, 0)
    files = [root / "matrix" / f"{layout}.en-zh.dev100.b2.c{clients}.w{workers}.r0.release.json"
             for clients, workers in [(1, 1), (32, 4)]]
    for clients, workers in [(1, 1), (8, 4), (32, 4)]:
        for cycle in range(3 if clients == 8 else 1):
            for tag in ("base", "release"):
                files.append(root / "linux/light" /
                             f"{layout}.en-zh.dev100.b2.c{clients}.w{workers}.r{cycle}.{tag}.json")
    files.extend(sorted((root / "linux/partition").glob(f"{layout}.en-zh.dev100.b2.c8.w*.json")))
    checks = []
    for path in files:
        cycle = int(path.name.split(".")[-3][1:])
        rows = index_report(path, manifest, cycle)
        diff = compare(canonical, rows, manifest)
        if diff["mismatches"]:
            raise ValueError(f"Cross-host generation changed in {path.name}: {diff['mismatches'][0]}")
        meta = json.loads(path.read_bytes())["summary"]
        mask = 85 if path.parent.name == "matrix" else 15
        if meta["affinity"] != mask or meta["cores"] != 4 or not meta["avx2"] or not meta["fma"]:
            raise ValueError("Unexpected CPU configuration in " + path.name)
        checks.append(dict(path=path.relative_to(root).as_posix(), sha256=digest(path),
                           success=meta["success"], matchingRows=diff["matchingRows"]))
    return checks


def batch_checks(layout, manifest):
    family = layout.split("-")[0]
    checks = []
    for host, single_folder, mask in (("reference", FORMAL, 85), ("linux", HERE.parent / "linux/light", 15)):
        folder = HERE.parent / host / "converted-batched"
        selection = json.loads((folder / "selection.json").read_bytes())[family]
        size, workers, intra = selection["best"]
        for cycle in range(3):
            path = folder / "dev" / f"{family}.float32.dev.en-zh.100.batch{size}.w{workers}x{intra}.c8.r{cycle}.json"
            single = single_folder / f"{family}.float32.dev.en-zh.100.w4x1.c8.r{cycle}.json"
            reference = index_report(single, manifest, cycle)
            rows = index_report(path, manifest, cycle)
            meta = json.loads(path.read_bytes())["summary"]
            if (meta["affinity"], meta["clients"], meta["workers"], meta["intra"], meta["batchSize"]) != (
                    mask, 8, workers, intra, size):
                raise ValueError("Unexpected batch resources in " + path.name)
            members = [key for batch in meta["calls"] for key in batch]
            if sorted(members) != sorted(manifest) or any(len(batch) > size for batch in meta["calls"]):
                raise ValueError("Invalid CT2 batch membership in " + path.name)
            for number, batch in enumerate(meta["calls"]):
                if any(rows[key]["output"]["batch"] != number for key in batch):
                    raise ValueError("Returned batch ID differs from submitted batch in " + path.name)
            diff = compare(reference, rows, manifest)
            if diff["mismatches"] or diff["differences"]:
                raise ValueError("Single-row and batched CT2 disagree in " + path.name)
            checks.append(dict(path=path.relative_to(HERE.parent).as_posix(), sha256=digest(path),
                               matchingRows=diff["matchingRows"], sizes=[len(batch) for batch in meta["calls"]]))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--scale", action="store_true", help="Include Windows and Linux concurrency runs")
    parser.add_argument("--batches", action="store_true", help="Compare tuned Windows and Linux CT2 batches")
    args = parser.parse_args()
    corpus = DATA / "data/dev.en-zh.jsonl"
    manifest = {row["id"]: row for row in map(json.loads, corpus.read_bytes().splitlines())}
    if len(manifest) != 100:
        raise ValueError("Expected 100 unique dev inputs")
    audit = dict(corpusSha256=digest(corpus), models={})
    for layout in ("marian-f32", "marian-f16", "marian-q8_0", "small100", "m2m100"):
        item = audit_model(layout, args.work, manifest, include_linux=args.scale)
        if args.scale:
            item["scaleChecks"] = scale_checks(layout, manifest)
        if args.batches and layout in ("marian-f32", "small100", "m2m100"):
            item["batchChecks"] = batch_checks(layout, manifest)
        audit["models"][layout] = item
        print(layout, "native vs CT2 by round", [r["ct2Matches"] for r in item["rounds"]])
    (HERE / "quality/light-final.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
