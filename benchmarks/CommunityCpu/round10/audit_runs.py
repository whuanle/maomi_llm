"""Audit three-way replays and the separate scheduler and mapping experiments."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round9"))
from report import tensor_checks, windows_tail
from aggregate import FAMILIES, LAB, aggregate, metrics, save, translation, translation_runs, vision
from compare_boxes import compare
from summarize import read_csv
from final_yolo import verify_boxes

ROOT = LAB / "r10"
WIN = ROOT / "win"
LINUX = ROOT / "linux"


def staged_assemblies():
    for platform in (WIN, LINUX):
        versions = ["base", "candidate", "gate", "slots", "n128", "n1024"]
        if platform == LINUX:
            versions.extend(["n32", "n8"])
        mt = "bin" if platform == WIN else "mt"
        for version in [*versions, "final"]:
            modules = {}
            if version != "final":
                modules[mt] = ["Runner", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Translation.M2M100",
                               "Maomi.LLM.Runtime.Translation.Marian"]
            if version in ("base", "candidate", "final"):
                modules["vision"] = ["Maomi.LLM.VisionCpu", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Vision.Yolo",
                                     "Microsoft.ML.OnnxRuntime"]
            for app, names in modules.items():
                for name in names:
                    path = platform / version / app / (name + ".dll")
                    yield dict(platform=platform.name, version=version, app=app, module=name,
                               sha256=sha256(path.read_bytes()).hexdigest())


def verify_settings():
    for platform in ("win", "linux"):
        for family in FAMILIES:
            settings = set()
            for turn in range(3):
                runs = translation_runs(platform, family, turn, ROOT, "mt10", include_pairs=False)
                for _, engine, _, folder in runs:
                    if engine != "ct2":
                        s = json.loads((folder / "results.json").read_bytes())["summary"]
                        settings.add(tuple(s[key] for key in ("path", "runtime", "avx2", "vnni", "avx512", "fma")))
            if len(settings) != 1:
                raise ValueError((platform, family, settings))


def long_yolo(checks, folder, decoder):
    names = None
    for turn in range(3):
        base = LINUX / "long" / f"base-{turn}"
        for engine in ("base", "candidate", "ort"):
            dest = LINUX / folder / f"{engine}-{turn}"
            s = json.loads((dest / "summary.json").read_bytes())
            kind = "ort" if engine == "ort" else "managed"
            if (not (dest / "done").exists() or s["samples"] != 1000 or s["visibleCpus"] != 4
                    or s["args"][1:3] != ["coco-long", "test0.txt"] or s["engine"] != kind
                    or s["args"][4:] != [kind, "4", "1", "1000", "0.25", "0.45", decoder]):
                raise ValueError(dest)
            rows = read_csv(dest / "samples.csv")
            files = [r["file"] for r in rows]
            if names is None:
                names = files
            if files != names or len(set(files)) != 1000:
                raise ValueError(dest)
            out = LINUX / folder / "iou" / dest.name
            compare(base, dest, out)
            stats = json.loads((out / "summary.json").read_bytes())["0.25"]
            if stats["images"] != 1000 or stats["unmatched_old"] or stats["unmatched_new"]:
                raise ValueError((dest, stats))
            if engine == "candidate" and (stats["max_xywh"] or stats["max_confidence"]):
                raise ValueError(dest)
            checks.append(dict(decoder=decoder, engine=engine, turn=turn, allocated_mib=s["allocatedBytes"] / 2**20, **stats))
            yield metrics(f"linux/yolo-1000/{decoder}", engine, str(turn), [float(r["ms"]) for r in rows], s["seconds"],
                          s["cpuMs"], s["peakBytes"], s["loadMs"], s["firstMs"], s["samples"])


def retained_yolo():
    for platform in (WIN, LINUX):
        cases = ["short"] if platform == WIN else ["short", "long", "reuse"]
        for case in cases:
            count = 100 if case == "short" else 1000
            decoder = "reuse" if case == "reuse" else "skia"
            for turn in range(3):
                dest = platform / "retained" / f"{case}-{turn}"
                s = json.loads((dest / "summary.json").read_bytes())
                manifest = f"test{turn}.txt" if case == "short" else "test0.txt"
                if (not (dest / "done").is_file() or s["samples"] != count or s["visibleCpus"] != 4
                        or (s["engine"], s["decoder"], s["threads"], s["workers"]) != ("managed", decoder, 4, 1)
                        or s["args"][2] != manifest
                        or s["args"][4:] != ["managed", "4", "1", str(count), "0.25", "0.45", decoder]):
                    raise ValueError(dest)
                rows = read_csv(dest / "samples.csv")
                if [r["file"] for r in rows] != verify_boxes(platform, case, turn, platform == WIN):
                    raise ValueError(dest)
                result = metrics(f"{platform.name}/yolo/{case}", "retained", str(turn), [float(r["ms"]) for r in rows],
                                 s["seconds"], s["cpuMs"], s["peakBytes"], s["loadMs"], s["firstMs"], s["samples"])
                result["allocated_mib"] = s["allocatedBytes"] / 2**20
                yield result


def probes():
    for platform in ("win", "linux"):
        views = ["base", "candidate", "n1024"]
        if platform == "linux":
            views += ["n32", "n8"]
        experiments = [
            ("gates", ["base", "gate"], ["m2m100"], range(2)),
            ("reservations", ["base", "slots"], ["m2m100"], range(2)),
            ("sparse", views, FAMILIES[:2], range(1)),
        ]
        for group, engines, families, turns in experiments:
            for family in families:
                for turn in turns:
                    runs = translation_runs(platform, family, turn, ROOT, "mt10", include_pairs=False)
                    reference = json.loads((next(runs)[3] / "results.json").read_bytes())
                    for engine in engines:
                        path = ROOT / platform / group / family / f"{engine}-{turn}" / "results.json"
                        report = json.loads(path.read_bytes())
                        s = report["summary"]
                        for key in ("family", "path", "clients", "workers", "layout", "affinity", "cores", "beam", "adapter"):
                            if s[key] != reference["summary"][key]:
                                raise ValueError((path, key))
                        if s["success"] != 100 or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
                            raise ValueError(path)
                        for row, old in zip(report["results"], reference["results"], strict=True):
                            if row["status"] != "ok" or row["id"] != old["id"] or row["output"] != old["output"]:
                                raise ValueError((path, row["id"]))
                        variant = "n128" if group == "sparse" and engine == "candidate" else engine
                        app = ROOT / platform / variant / ("mt" if platform == "linux" else "bin")
                        module = "Marian" if family == "marian" else "M2M100"
                        for key, name in (("runner", "Runner"), ("assembly", f"Maomi.LLM.Runtime.Translation.{module}")):
                            if sha256((app / f"{name}.dll").read_bytes()).hexdigest() != s[key].lower():
                                raise ValueError((path, key))
                        yield metrics(f"{platform}/{group}/{family}", variant, str(turn),
                                      [r["ms"] for r in report["results"]], s["seconds"], s["cpuMs"],
                                      s["peak"], s["loadMs"], s["firstMs"], s["success"])


def main():
    verify_settings()
    assemblies = list(staged_assemblies())
    checks, memory, boxes, long_boxes = [], [], [], []
    three, six = [], []
    for row in translation(checks, ROOT, linux_folder="mt10", memory=memory, pair_names=None):
        group = six if row["workload"] == "win/m2m100" else three
        group.append(row)
    six.extend(vision(boxes, "win", [WIN / "yolo/batch1", WIN / "yolo/batch2"]))
    six.extend(vision(boxes, "linux", [LINUX / name / "yolo" for name in ("measured", "reverse")]))
    runs = three + six
    summary = aggregate(three) + aggregate(six, "012345")
    tail = list(windows_tail(ROOT))
    tensors = list(tensor_checks(WIN, LINUX))
    extra = list(probes())
    extended = list(long_yolo(long_boxes, "long", "skia"))
    extended.extend(long_yolo(long_boxes, "reuse", "reuse"))
    retained = list(retained_yolo())
    if len(retained) != 12 or sum(row["n"] for row in retained) != 6600:
        raise ValueError("Incomplete retained YOLO run")
    if (len(runs), len(summary), len(checks), len(boxes), len(tail), len(tensors), len(extra)) != (99, 24, 63, 36, 18, 12, 32):
        raise ValueError("Incomplete R10 run")
    save(HERE / "rounds.csv", runs)
    save(HERE / "medians.csv", summary)
    save(HERE / "translation.csv", checks)
    save(HERE / "process-memory.csv", memory)
    save(HERE / "windows-tail.csv", tail)
    save(HERE / "yolo.csv", boxes)
    save(HERE / "tensors.csv", tensors)
    save(HERE / "probes.csv", extra)
    save(HERE / "assemblies.csv", assemblies)
    save(HERE / "long-rounds.csv", extended)
    save(HERE / "long-medians.csv", aggregate(extended))
    save(HERE / "long-yolo.csv", long_boxes)
    save(HERE / "retained-rounds.csv", retained)
    save(HERE / "retained-medians.csv", aggregate(retained))
    for group in (runs, extra, extended, retained):
        print(len(group), "processes,", sum(row["n"] for row in group), "samples")


if __name__ == "__main__":
    main()
