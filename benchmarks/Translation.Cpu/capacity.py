"""Select the four-core eight-client cohorts. Check the workload and adjacent baselines."""
import csv
import json
import random
from collections import defaultdict
from fnmatch import fnmatchcase

from report import load, write
from run import HERE

LIGHT = ["marian-f32", "marian-f16", "marian-q8_0", "small100", "m2m100"]
DECODERS = ["plamo", "hunyuan", "index"]


def read_csv(name):
    with (HERE / name).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def cohorts(linux):
    for pair in ("en-zh", "zh-en"):
        stem = f"qingyi.{pair}.dev100.b2.c8.w4."
        if linux:
            base = "linux/dev/" + stem + "base.json"
            single = "linux/paired/" + stem + "size1.json"
            batch = "linux/paired/" + stem + "size2.json"
            ref = "linux/batched/dev/"
        else:
            base = "quiet/" + stem + "base.json"
            single = "quiet/" + stem + "pair.json"
            batch = "quiet/" + stem + "double.json"
            ref = "quiet/dev/"
        yield "qingyi", pair, [base, single, batch], [ref + pair + ".batch1.w4x1.json",
                                                      ref + pair + ".batch8.w1x4.json"]

    light = "linux/light/" if linux else "light-final/"
    converted = "linux/" if linux else "reference/"
    for model in LIGHT:
        stem = light + model + ".en-zh.dev100.b2.c8.w4."
        family = model.split("-")[0]
        refs = []
        if model in ("marian-f32", "small100", "m2m100"):
            prefix = family + ".float32.dev.en-zh.100."
            refs = [light + prefix + "w4x1.c8.json", converted + "converted-batched/dev/" + prefix + "batch*.c8.json"]
        native = [stem + "base.json", stem + "release.json"]
        if model == "marian-f32":
            batch = ("linux/" if linux else "") + "marian-batched/marian-f32.en-zh.dev100.b2.c8.w8."
            native.append(batch + "marian-batch.json")
        yield model, "en-zh", native, refs

    for model in DECODERS:
        stem = ("linux/light/" if linux else "matrix/") + model + ".en-zh.dev100.b2.c8.w1."
        single = stem + ("release.json" if linux else "candidate.json")
        batch = stem + "batch3.json" if linux else f"decoder/results/batch/{model}.en-zh.dev100.c8.batch3.json"
        yield model, "en-zh", [stem + "base.json", single, batch], []


def main():
    series = {r["series"]: r for r in read_csv("summary.csv")}
    files = defaultdict(list)
    for r in read_csv("rounds.csv"):
        parts = r["file"].split(".")
        key = ".".join(p for p in parts if not (p.startswith("r") and p[1:].isdigit()))
        files[key].append(r["file"])

    def resolve(pattern):
        matches = [k for k in series if fnmatchcase(k, pattern)]
        if len(matches) != 1:
            raise ValueError((pattern, matches))
        return series[matches[0]]

    results = []
    for linux in (False, True):
        platform = "Linux" if linux else "Windows"
        for model, pair, native, references in cohorts(linux):
            rounds = 1 if linux and model in DECODERS else 3
            builds = [resolve(key) for key in native]
            engines = [resolve(key) for key in references]
            fastest = max(engines, key=lambda r: float(r["rate"]), default=None)
            base = float(builds[0]["rate"])
            original = {}
            orders = []
            for cycle in range(rounds):
                manifest = HERE / f"reference/data/dev.{pair}.jsonl"
                order = [json.loads(line)["id"] for line in manifest.read_bytes().splitlines()]
                random.Random(20261223 + cycle).shuffle(order)
                orders.append(order)
            for i, item in enumerate(builds + engines):
                assert int(item["rounds"]) == rounds and int(item["sent"]) == rounds * 100, item["series"]
                assert len(files[item["series"]]) == rounds
                for cycle, path in enumerate(sorted(files[item["series"]])):
                    raw = load(HERE / path)
                    meta = raw["summary"]
                    assert meta["clients"] == 8 and len(raw["results"]) == 100
                    assert [r["id"] for r in raw["results"]] == orders[cycle], path
                    assert meta.get("remainingBudget", 0) in (0, None), path
                    mask = meta.get("affinity", meta.get("metadata", {}).get("mask"))
                    assert int(mask) == (15 if linux else 85), (path, mask)
                    current = {}
                    for r in raw["results"]:
                        out = r["output"] or {}
                        current[r["id"]] = (r["status"], out.get("text"), out.get("inputTokens"),
                                            out.get("generated"), out.get("limit"), out.get("ids"))
                    assert len(current) == 100
                    if not original:
                        original = current
                    assert original.keys() == current.keys(), path
                    if model == "marian-f32" and item["series"].endswith(".marian-batch.json"):
                        matched = load(HERE / path.replace(".marian-batch.json", ".base.json"))
                        assert [(r["id"], r["status"], r["output"]) for r in matched["results"]] == [
                            (r["id"], r["status"], r["output"]) for r in raw["results"]], path
                    if i < len(builds) or model != "qingyi":
                        assert current == original, (path, [k for k in current if current[k] != original[k]])
                rate = float(item["rate"])
                ratio = rate / float(fastest["rate"]) if fastest and i == len(builds) - 1 else None
                role = ["base", "single", "batch"][i] if i < len(builds) else ["CT2 single", "CT2 batch"][i-len(builds)]
                results.append(dict(platform=platform, model=model, pair=pair, mode=role,
                                    relativeToBase=rate/base if i < len(builds) else None,
                                    bestReference=fastest["series"] if ratio else None,
                                    relativeToBestReference=ratio, **item))
    write("capacity.csv", results)


if __name__ == "__main__":
    main()
