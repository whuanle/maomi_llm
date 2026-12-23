"""Pair Linux and Windows measurements by model, split, language, concurrency and shuffle round."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from corpus import ROOT, digest
from score import compare, index_report, score
from summarize import manifest, verify_metrics, verify_tokenizer, write


WINDOWS = {"dev": ROOT.parent / "final", "devtest": ROOT.parent / "acceptance",
           "light": ROOT.parent / "light-final", "partition": ROOT.parent / "partition"}
DECODERS = {"plamo": "Plamo", "hunyuan": "Hunyuan", "index": "IndexTranslate"}
NATIVE = re.compile(
    r"(?P<model>[^.]+)\.(?P<pair>\w+-\w+)\.(?P<split>devtest|dev)(?P<size>\d+)"
    r"\.b2\.c(?P<clients>\d+)\.w(?P<workers>\d+)\.r(?P<cycle>\d+)\.(?P<label>base|release|candidate|batch3)\.json")


def find_groups(directory, *, partition=False):
    groups = defaultdict(dict)
    for path in sorted(directory.glob("*.json")):
        match = NATIVE.fullmatch(path.name)
        if match:
            key = (match["model"], match["pair"], match["split"], int(match["clients"]), int(match["cycle"]))
            if partition:
                key += (int(match["workers"]),)
            label = match["label"]
        elif path.name.startswith("ct2.") or ".float32." in path.name:
            if partition:
                continue
            meta = json.loads(path.read_bytes())["summary"]
            if meta["family"] == "qingyi" and meta["beam"] != 2:
                continue
            model = "marian-f32" if meta["family"] == "marian" else meta["family"]
            split, pair, _ = meta["input"].split(".")
            key = model, pair, split, meta["clients"], meta["round"]
            label = "ct2"
        else:
            continue
        if label in groups[key]:
            raise ValueError(f"Duplicate {label} in {directory}: {key}")
        groups[key][label] = path
    return groups


def add_windows_matrix(windows):
    for key, files in find_groups(ROOT.parent / "matrix").items():
        if key[0] in DECODERS or key[3] in (1, 32):
            windows[key].update(files)
    for path in (ROOT.parent / "decoder/results/batch").glob("*.c8.batch3*.json"):
        fields = path.stem.split(".")
        cycle = int(fields[-1][1:]) if fields[-1].startswith("r") else 0
        windows[fields[0], fields[1], "dev", 8, cycle]["batch3"] = path


def add_paired(groups, directory):
    for key, files in groups.items():
        model, pair, split, clients, cycle = key
        if model != "qingyi" or split not in ("dev", "devtest"):
            continue
        count = 100 if split == "dev" else 1012
        for path in directory.glob(f"qingyi.{pair}.{split}{count}.b2.c{clients}.w*.r{cycle}.size*.json"):
            label = path.stem.split(".")[-1]
            if label in files:
                raise ValueError("Duplicate batch layout in " + str(directory))
            files[label] = path
        if directory == ROOT.parent / "paired" and clients == 32:
            double = ROOT.parent / "quiet" / f"qingyi.{pair}.dev100.b2.c32.w4.r{cycle}.double.json"
            if double.exists():
                files.setdefault("size2", double)


def light_tuning(folder):
    candidates = defaultdict(list)
    canonical = {}
    corpus = ROOT / "data/tune.en-zh.jsonl"
    samples = manifest(corpus)
    for path in sorted(folder.glob("*.float32.tune.en-zh.*.json")):
        meta = json.loads(path.read_bytes())["summary"]
        family = meta["family"]
        if (meta["affinity"], meta["clients"], meta["round"], meta["inputSha256"]) != (15, 8, 0, digest(corpus)):
            raise ValueError("Unexpected tuning run in " + path.name)
        rows = index_report(path, samples, 0)
        verify_metrics(meta, [row for row in rows.values() if row["status"] == "ok"])
        reference = canonical.setdefault(family, rows)
        delta = compare(reference, rows, samples)
        candidates[family].append(dict(report=path.name, sha256=digest(path), workers=meta["workers"],
                                       intra=meta["intra"], rate=meta["rate"], p95=meta["p95"],
                                       success=meta["success"], differences=delta["differences"]))
    selection = {}
    for family, runs in candidates.items():
        complete = {(row["workers"], row["intra"]) for row in runs if row["success"] == len(samples)}
        selected = None
        if complete == {(1, 4), (2, 2), (4, 1)} and len(runs) == 3:
            winner = max(runs, key=lambda row: row["rate"])
            selected = [winner["workers"], winner["intra"]]
        selection[family] = dict(candidates=runs, selected=selected)
    return selection


def verify_variants(root, section):
    checks = []
    for path in sorted((root / section).glob("*.dev100.*.json")):
        model, pair, _, _, clients, workers, cycle, version, _ = path.name.split(".")
        family = model.split("-")[0]
        cycle = int(cycle[1:])
        corpus = ROOT / "data" / f"dev.{pair}.jsonl"
        samples = manifest(corpus)
        meta = json.loads(path.read_bytes())["summary"]
        if (meta["affinity"], meta["cores"], meta["clients"], meta["workers"], meta["family"]) != (
                15, 4, int(clients[1:]), int(workers[1:]), family):
            raise ValueError("Unexpected Linux configuration in " + path.name)
        if section == "threshold":
            if family != "qingyi" or version not in ("mac1", "mac8") or meta["beam"] != 2:
                raise ValueError("Invalid projection threshold run")
            baseline = root / "dev" / f"qingyi.{pair}.dev100.b2.{clients}.{workers}.r{cycle}.base.json"
        else:
            if model != "marian-f32" or version not in ("marian-batch", "base"):
                raise ValueError("Invalid vocabulary batch run")
            if version == "marian-batch" and (max(meta["permitPeaks"]) > 4 or meta["remainingBudget"] != 0):
                raise ValueError("Marian CPU or memory budget violation")
            baseline = root / "light" / f"marian-f32.{pair}.dev100.b2.c8.w4.r{cycle}.base.json"
        rows = index_report(path, samples, cycle)
        verify_tokenizer(family, rows)
        verify_metrics(meta, [row for row in rows.values() if row["status"] == "ok"])
        comparison = compare(index_report(baseline, samples, cycle), rows, samples)
        if comparison["mismatches"] or meta["success"] != len(samples):
            raise ValueError("Linux native output changed in " + path.name)
        checks.append(dict(report=path.name, sha256=digest(path), assembly=meta["assembly"],
                           baseline=baseline.name, baselineSha256=digest(baseline),
                           rate=meta["rate"], p95=meta["p95"], **comparison))
    return checks


def evaluate(key, linux, windows, differences, standard=None):
    model, pair, split, clients, cycle = key[:5]
    workers = key[5] if len(key) == 6 else None
    corpus = ROOT / "data" / f"{split}.{pair}.jsonl"
    samples = manifest(corpus)
    family = model.split("-")[0]
    expected = ["release"] if workers is not None and family in DECODERS else ["base", "release"]
    if workers is None and (model == "qingyi" or (clients == 8 and model in ("marian-f32", "small100", "m2m100"))):
        expected.append("ct2")
    if workers is None and family in DECODERS:
        expected.append("batch3")
    sizes = sorted(label for label in linux if label.startswith("size"))
    expected.extend(sizes)
    result = dict(model=model, pair=pair, split=split, clients=clients, round=cycle,
                  corpusSha256=digest(corpus), count=len(samples), missing=[], reports={}, comparisons={})
    rows = {}
    if workers is not None:
        result["partitionWorkers"] = workers
    for system, files, affinity in [("linux", linux, 15), ("windows", windows, 85)]:
        for label in expected:
            if label == "release" and label not in files and "candidate" in files:
                label = "candidate"
            name = f"{system}.{label}"
            if label not in files:
                result["missing"].append(name)
                continue
            path = files[label]
            meta = json.loads(path.read_bytes())["summary"]
            diagnostic = system == "windows" and split == "devtest" and (label == "ct2" or label in sizes)
            mask = affinity
            if diagnostic:
                mask = 61440 if label == "ct2" else 1280
            actual_mask = meta.get("affinity", meta.get("metadata", {}).get("mask"))
            expected_family = DECODERS[family] if label == "batch3" else family
            if (int(actual_mask), meta["clients"], meta["family"]) != (mask, clients, expected_family):
                raise ValueError("Unexpected platform, concurrency or model in " + str(path))
            if workers is not None and meta["workers"] != workers:
                raise ValueError("Unexpected worker layout in " + str(path))
            if label in sizes and (label != f"size{meta['size']}" or meta["permits"] > 4):
                raise ValueError("Unexpected batch layout in " + str(path))
            if family == "qingyi" and meta["beam"] != 2:
                raise ValueError("Unexpected beam in " + str(path))
            if label == "ct2" and meta["inputSha256"] != result["corpusSha256"]:
                raise ValueError("Reference corpus changed in " + str(path))
            if label == "ct2" and family != "qingyi":
                receipt = ROOT / "conversion" / f"{family}-float32.json"
                if meta["source"] != json.loads(receipt.read_bytes()) or meta["computeType"] != "float32":
                    raise ValueError("Different F32 conversion in " + str(path))
            rows[name] = index_report(path, samples, cycle)
            if label == "ct2":
                verify_metrics(meta, [row for row in rows[name].values() if row["status"] == "ok"])
            if split == "dev":
                verify_tokenizer(family, rows[name])
            metrics = score(path, rows[name], samples, pair.split("-")[1])
            metrics.update(affinity=mask, diagnosticOnly=diagnostic, workers=meta.get("workers"), intra=meta.get("intra"),
                           assembly=meta.get("assembly"), peak=meta["peak"], rate=meta["rate"], p95=meta["p95"])
            result["reports"][name] = metrics

    def record(first, second):
        if first not in rows or second not in rows:
            return
        delta = compare(rows[first], rows[second], samples)
        detail = delta.pop("mismatches")
        if detail:
            # Repeated rounds and concurrency levels often have the same differences.
            signature = json.dumps(detail, ensure_ascii=False, sort_keys=True)
            delta["mismatchSet"] = differences.setdefault(signature, len(differences))
        result["comparisons"][f"{first} -> {second}"] = delta

    for system in ["linux", "windows"]:
        current = system + (".candidate" if system + ".candidate" in rows else ".release")
        record(system + ".base", current)
        record(current, system + ".ct2")
        record(current, system + ".batch3")
        for label in sizes:
            record(current, system + "." + label)
    record("windows.candidate", "linux.release")
    for label in expected:
        record("windows." + label, "linux." + label)
    if standard:
        result["standardReports"] = {}
        for label in ("base", "release"):
            if label not in standard:
                continue
            path = standard[label]
            name = "linux.standard." + label
            rows[name] = index_report(path, samples, cycle)
            result["standardReports"][name] = dict(report=path.name, sha256=digest(path))
            record(name, "linux." + label)
    return result


def main(args):
    differences = {}
    results = []
    tuning = light_tuning(args.linux / "light-tune") if "light" in args.sections else {}
    for section in args.sections:
        partition = section == "partition"
        groups = find_groups(args.linux / section, partition=partition)
        windows = find_groups(WINDOWS[section], partition=partition)
        standard = find_groups(args.linux / "light") if partition else {}
        if section == "light":
            add_windows_matrix(windows)
        if section in ("dev", "devtest"):
            add_paired(groups, args.linux / "paired")
            add_paired(windows, ROOT.parent / "paired")
        if section == "devtest":
            for key, files in find_groups(ROOT / "acceptance").items():
                if "ct2" in files:
                    windows[key]["ct2"] = files["ct2"]
        for key in sorted(groups):
            result = evaluate(key, groups[key], windows[key], differences, standard.get(key[:5]))
            result["section"] = section
            selected = tuning.get(key[0].split("-")[0], {}).get("selected")
            reference = result["reports"].get("linux.ct2")
            if selected and reference and [reference["workers"], reference["intra"]] != selected:
                raise ValueError("Unexpected Linux F32 configuration in " + reference["report"])
            results.append(result)
            print(section, *key, {name: item["matchingRows"] for name, item in result["comparisons"].items()},
                  "missing", result["missing"], flush=True)
    if not results:
        raise FileNotFoundError("No Linux reports in " + str(args.linux))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    supplements = {folder: verify_variants(args.linux, folder)
                   for section, folder in (("dev", "threshold"), ("light", "marian-batched"))
                   if section in args.sections}
    write(args.out, dict(groups=results, mismatchSets=[json.loads(data) for data in differences],
                         lightTuning=tuning, variants=supplements))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--linux", type=Path, default=ROOT.parent / "linux")
    parser.add_argument("--sections", nargs="+", choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument("--out", type=Path, default=ROOT / "audit/linux.json")
    main(parser.parse_args())
