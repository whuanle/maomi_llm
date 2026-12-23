"""Recompute decoder diagnostics and validate the complete paired output traces."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REFERENCE = HERE.parent / "reference"
FAMILIES = {"Plamo": "plamo", "Hunyuan": "hunyuan", "IndexTranslate": "index"}


def records(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8-sig").splitlines()]


def write_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    wall = sum(r["ms"] for r in rows)
    successful = [r["ms"] for r in rows for output in r["outputs"]
                  if output["Text"].strip() and not output["ForcedEos"]]
    p95 = sorted(successful)[math.ceil(.95 * len(successful)) - 1]
    return dict(success=len(successful), seconds=wall / 1000, perSecond=1000 * len(successful) / wall,
                p95Ms=p95, medianLastFirstMs=median(max(r["first"]) for r in rows),
                cpuMsPerSuccess=sum(r["cpuMs"] for r in rows) / len(successful),
                bytesPerSuccess=sum(r["allocated"] for r in rows) / len(successful),
                peakBytes=max(r["PeakWorkingSet64"] for r in rows))


def compare_perf():
    rows = []
    changes = []
    for family in FAMILIES:
        for layout in ("bf16", "q8_0", "q4_k", "q4_k_m"):
            name = f"{family}-{layout}.jsonl"
            base = records(RESULTS / "baseline-fixed" / name)
            candidate = records(RESULTS / "optimized" / name)
            assert len(base) == len(candidate) == 11
            for key in ("family", "ProfileName", "permits", "mask", "version", "avx2", "fma", "avx512"):
                assert base[0][key] == candidate[0][key], (name, key)
            for old, new in zip(base[1:], candidate[1:], strict=True):
                for key in ("round", "size", "sources", "outputs"):
                    assert old[key] == new[key], (name, key)
                for item in new["outputs"]:
                    assert len(item["Ids"]) == item["Cache"] + 1
            outputs = {}
            for request in candidate[2:]:
                for source, item in zip(request["sources"], request["outputs"], strict=True):
                    assert outputs.setdefault(source, item) == item
            assert len(outputs) == 5
            if layout == "bf16":
                reference = outputs
            else:
                for source, current in outputs.items():
                    original = reference[source]
                    start = original["Prompt"]
                    assert current["Prompt"] == start and current["Ids"][:start] == original["Ids"][:start]
                    before, after = original["Ids"][start:], current["Ids"][start:]
                    if before == after:
                        assert original["Text"] == current["Text"]
                        continue
                    first = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
                    changes.append(dict(model=family, layout=layout, source=source, firstDifference=first,
                                        bf16Id=before[first:first+1], layoutId=after[first:first+1],
                                        bf16Length=len(before), layoutLength=len(after),
                                        bf16Text=original["Text"], layoutText=current["Text"]))
            for version, (meta, cold, *queries) in (("base", base), ("candidate", candidate)):
                assert cold["round"] == 0
                rounds = [metrics([r for r in queries if r["round"] == n]) for n in range(1, 4)]
                rates = [r["perSecond"] for r in rounds]
                rows.append(dict(model=family, layout=layout, version=version, loadMs=meta["loadMs"],
                                 firstMs=cold["ms"], reserved=meta["reserved"], minRate=min(rates),
                                 medianRate=median(rates), maxRate=max(rates), **metrics(queries)))
    write_csv("summary.csv", rows)
    write_csv("layout-differences.csv", changes)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        print(a["model"], a["layout"], *(f"{r['medianRate']:.3f} [{r['minRate']:.3f}, {r['maxRate']:.3f}]"
              for r in (a, b)), *(f"{a[k]:.0f}/{b[k]:.0f}" for k in ("p95Ms", "cpuMsPerSuccess", "medianLastFirstMs")))


def compare_profiles():
    rows = []
    for family in FAMILIES:
        digests = {}
        for version in ("profile-v1", "profile-v2"):
            seen = set()
            with (RESULTS / version / (family + ".csv")).open(encoding="utf-8-sig") as stream:
                timers = defaultdict(float)
                for item in csv.DictReader(stream):
                    key = int(item["request"]), int(item["step"])
                    seen.add(key)
                    assert digests.setdefault(key, item["logitSha256"]) == item["logitSha256"], (family, key)
                    if key[0] > 1:
                        timers[key[1] == 1, item["stage"]] += float(item["ms"])
            assert seen == {(request, step) for request in range(1, 4) for step in range(1, 4)}
            prompts = records(RESULTS / version / (family + ".jsonl"))[1:]
            outputs = [(r["sources"], r["outputs"]) for r in prompts]
            if version == "profile-v1":
                original = outputs
            else:
                assert original == outputs
            for first in (True, False):
                row = dict(model=family, version=version, phase="prefill" if first else "decode")
                for stage in ("forward", "gate-up", "down", "other-projection", "vocabulary", "normalize",
                              "full-attention", "linear-chunk", "linear-recurrent", "encode", "select"):
                    row[stage] = round(timers[first, stage], 5)
                rows.append(row)
                print(*list(row.values())[:8])
        assert len(digests) == 9
    write_csv("stages.csv", rows)


def compare_fixed():
    for family, reference in FAMILIES.items():
        data = json.loads((RESULTS / "fixed-prefix" / f"{reference}.json").read_bytes())
        requests = records(RESULTS / "profile-v1" / (family + ".jsonl"))[1:]
        with (RESULTS / "profile-v1" / (family + ".csv")).open(encoding="utf8") as file:
            hashes = {(int(r["request"]), int(r["step"])): r["logitSha256"].lower() for r in csv.DictReader(file)}
        rows = data["results"]
        assert len(rows) == len(hashes) == 9
        for row, key in zip(rows, sorted(hashes), strict=True):
            request, step = key
            assert (row["request"], row["step"]) == key
            expected = requests[request - 1]["outputs"][0]
            assert row["raw"]["native"]["sha256"] == hashes[key]
            assert row["prompt"] + row["prefix"] == expected["Ids"][:expected["Prompt"] + step - 1]
            assert row["nativeCache"] == row["upstreamCache"] == expected["Prompt"] + step - 1
            assert row["selectedMatch"] == (row["nativeSelected"] == row["scores"]["upstream"]["top5"][0])
        state_errors = {kind: max(t["maxAbs"] for r in rows for t in r["cacheComparisons"][kind])
                        for kind in rows[0]["cacheComparisons"]}
        raw_error = max(r["raw"]["maxAbs"] for r in rows)
        score_error = max(r["scores"]["maxAbs"] for r in rows)
        top5 = sum(r["scores"]["native"]["top5"] == r["scores"]["upstream"]["top5"] for r in rows)
        print(family, "fixed top1 / top5", sum(r["selectedMatch"] for r in rows), top5,
              "max logits / scores", raw_error, score_error, "cache", state_errors)


def compare_business():
    for direction in ("en-zh", "zh-en"):
        corpus = {r["id"]: r["text"] for part in ("warmup", "business")
                  for r in records(REFERENCE / "data" / f"{part}.{direction}.jsonl")}
        for family, reference in FAMILIES.items():
            path = REFERENCE / "upstream" / f"{reference}.business.{direction}.2.r0.json"
            upstream = json.loads(path.read_text(encoding="utf-8"))
            native = records(RESULTS / "business-data" / direction / f"{family}-bf16.jsonl")
            for request, control in zip(native[1:], [upstream["summary"]["first"], *upstream["results"]], strict=True):
                item, expected = request["outputs"][0], control["output"]
                assert request["sources"] == [corpus[control["id"]]]
                assert item["Ids"][:item["Prompt"]] == expected["sourceIds"]
                assert item["Ids"][item["Prompt"]:] == expected["ids"]
                assert item["Text"] == expected["text"] and not item["ForcedEos"] and not expected["limit"]
    print("Verified upstream prompt, generation and text for 12 business and 6 warmup samples.")


def compare_probes():
    for trial in ("probe", "repeat"):
        shapes = defaultdict(lambda: ([], [], set()))
        for path in (RESULTS / "probe").glob(f"{trial}-*.csv"):
            with path.open(encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    key = tuple(row[k] for k in ("format", "width", "columns", "rows"))
                    group = shapes[key]
                    group[int("base" not in path.name)].append(float(row["ms"]))
                    group[2].add(row["bits"])
        assert len(shapes) == 45
        for key, (before, after, hashes) in shapes.items():
            assert len(hashes) == 1 and len(before) == len(after) == 10, (trial, key)
            if key[0] == "Q8_0" and key[3] != "1":
                print(trial, *key, round(median(before) / median(after), 3))


if __name__ == "__main__":
    compare_perf()
    compare_profiles()
    compare_fixed()
    compare_business()
    compare_probes()
