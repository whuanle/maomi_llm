"""Rebuild the paired R7 tables from raw results. Run from the Windows lab."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "platforms"))
from audit import LAB, REF, aggregate, index_report, metrics, save, tiny, yolo
from windows_mt import FAMILIES

ROOT = LAB / "r7"
WIN = ROOT / "win"
LINUX = ROOT / "linux"
FIELDS = ("text", "ids", "generated", "limit", "sourceTokens", "inputTokens")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def translation_runs(platform, family, turn, root, linux_folder, *, include_pairs=True):
    workload = f"{platform}/{family}"
    for engine, name in (("base", "previous"), ("candidate", "filtered"), ("ct2", "ct2")):
        if platform == "linux":
            yield workload, engine, turn, root / "linux" / linux_folder / family / f"{engine}-{turn}"
        else:
            yield workload, engine, turn, root / "win/candidate" / f"{family}-{turn}" / name
            if family == "m2m100":
                yield workload, engine, turn + 3, root / "win/mt-reverse" / f"{family}-{turn}" / name
    if include_pairs and family != "marian":
        for engine in ("candidate", "final"):
            yield f"{platform}/blocks/{family}", engine, turn, root / platform / "blocks" / family / f"{engine}-{turn}"


def translation(checks, root=ROOT, *, linux_folder="mt7", memory=None, pair_names=("block8", "block16")):
    manifest = {r["id"]: r for r in lines(REF / "data/dev.en-zh.jsonl")}
    for family in FAMILIES:
        layout = "pool" if family == "marian" else "default"
        prefix = "pool" if family == "marian" else "maomi"
        for turn in range(3):
            frozen = LAB / "translation" / f"{family}-en-zh" / f"{prefix}-{turn}/results.json"
            expected = index_report(frozen, manifest, turn)
            for platform in ("win", "linux"):
                runs = translation_runs(platform, family, turn, root, linux_folder, include_pairs=pair_names is not None)
                for workload, engine, trial, d in runs:
                    if (platform == "linux" or "/blocks/" in workload) and not (d / "done").is_file():
                        raise ValueError(d)
                    path, = [p for p in d.rglob("*.json") if p.name != "command.json"]
                    s = json.loads(path.read_bytes())["summary"]
                    if (s["family"], s["clients"], s["affinity"], s["cores"], s["beam"], s["success"]) != (
                            family, 8, 85, 4, 1, 100):
                        raise ValueError(path)
                    if engine == "ct2":
                        if (s["ct2"], s["computeType"], s["batchSize"], s["intra"], s["workers"]) != (
                                "4.9.3", "float32", 8, 4, 1):
                            raise ValueError(path)
                    elif ((s["adapter"], s["layout"], s["workers"]) != ("FilteredAdapter", layout, 8)
                          or s["remainingBudget"] or max(s["permitPeaks"]) > 4):
                        raise ValueError(path)
                    if engine != "ct2":
                        app = root / platform / engine / ("bin" if platform == "win" else "mt")
                        module = "Marian" if family == "marian" else "M2M100"
                        for key, dll in (("runner", "Runner"), ("assembly", f"Maomi.LLM.Runtime.Translation.{module}")):
                            if sha256((app / f"{dll}.dll").read_bytes()).hexdigest() != s[key].lower():
                                raise ValueError(f"Incorrect {key} in {path}")
                    rows = index_report(path, manifest, turn)
                    matches = {field: sum(rows[i]["output"][field] == expected[i]["output"][field]
                                          for i in manifest) for field in FIELDS}
                    if min(matches.values()) != 100:
                        raise ValueError((path, matches))
                    if "/blocks/" in workload:
                        engine = pair_names[0] if engine == "candidate" else pair_names[1]
                    checks.append(dict(workload=workload, engine=engine, turn=trial, **matches,
                                       first_count=s.get("firstBatchSize", 1), allocated=s.get("allocatedBytes"),
                                       assembly=s["assembly"], runner=s.get("runner")))
                    if memory is not None:
                        memory.append(dict(workload=workload, engine=engine, turn=trial,
                                           loaded_mib=s["loaded"] / 2**20, rss_mib=s["rss"] / 2**20,
                                           peak_mib=s["peak"] / 2**20, controlled=s.get("budgetPeak"),
                                           managed_allocated=s.get("allocatedBytes"), vnni=s.get("vnni")))
                    yield metrics(workload, engine, str(trial), [r["ms"] for r in rows.values()], s["seconds"],
                                  s["cpuMs"], s["peak"], s["loadMs"], s["firstMs"], s["success"])


def vision(checks, platform, series):
    for batch, folder in enumerate(series):
        for turn in range(3):
            for engine, label in (("base", "old"), ("candidate", "new"), ("ort", "ort")):
                if platform == "win":
                    base, dest = folder / f"{turn}-old", folder / f"{turn}-{label}"
                else:
                    base, dest = folder / f"base-{turn}", folder / f"{engine}-{turn}"
                    if not (dest / "done").is_file():
                        raise ValueError(dest)
                s = json.loads((dest / "summary.json").read_bytes())
                kind = "ort" if engine == "ort" else "managed"
                if (s["engine"], s["threads"], s["workers"], s["visibleCpus"]) != (kind, 4, 1, 4):
                    raise ValueError(dest)
                if (s["args"][2] != f"test{turn}.txt" or s["options"]["ConfidenceThreshold"] != .25
                        or s["options"]["IouThreshold"] != .45 or s["samples"] != 100):
                    raise ValueError(dest)
                key = f"{platform}/yolo", engine, str(3 * batch + turn)
                results = []
                row = yolo(dest, base, key, results)
                exact = None
                if engine == "candidate" and platform == "win":
                    raw = folder / f"raw-{turn}-old"
                    files = list(raw.glob("*.output"))
                    if len(files) != 5:
                        raise ValueError(raw)
                    for source in files:
                        other = folder / f"raw-{turn}-new" / source.name
                        if source.stat().st_size != 84 * 8400 * 4 or source.read_bytes() != other.read_bytes():
                            raise ValueError(other)
                    exact = len(files)
                checks.append(dict(platform=platform, raw_exact=exact, **results[0]))
                yield row


def windows_tiny(checks, win=WIN):
    modes = [("base", "stock"), ("new", "stock"), ("base", "jit"), ("new", "jit"), ("reference", "ov")]
    for batch, folder in enumerate((win / "tiny-a", win / "tiny-b")):
        for mode in ("jit", "stock"):
            digest = sha256()
            for i in range(100):
                file = f"output/{i:06d}.bin"
                data = (folder / f"new-{mode}-3" / file).read_bytes()
                if len(data) != 640 * 640 * 4 or data != (LAB / f"det/{mode}-3" / file).read_bytes():
                    raise ValueError(file)
                digest.update(data)
            checks.append(dict(series=folder.name, mode=mode, exact=40960000, sha256=digest.hexdigest()))
        for turn in range(3):
            expected = [r["id"] for r in lines(LAB / f"det/stock-{turn}/rows.jsonl")]
            for build, mode in modes:
                d = folder / f"{build}-{mode}-{turn}"
                s = json.loads((d / "summary.json").read_bytes())
                rows = lines(d / "rows.jsonl")
                if (s["success"] != 100 or s["workers"] != 4 or any(r["error"] for r in rows)
                        or [r["id"] for r in rows] != expected):
                    raise ValueError(d)
                engine = {"new": "candidate", "base": "base", "reference": "ov"}[build]
                label = "jit" if mode == "jit" else "default"
                args = f"win/tiny/{label}", engine, str(batch * 3 + turn), [r["ms"] for r in rows]
                if engine == "ov":
                    if s["engine"] != "ov" or not s["details"]["static"] or s["cpus"] != [0, 2, 4, 6]:
                        raise ValueError(d)
                    yield metrics(*args, s["wall_ms"]/1000, s["cpu_ms"], s["peak_rss"],
                                  s["load_with_import_ms"], s["first_ms"], s["success"])
                else:
                    settings = json.loads((d / "command.json").read_bytes())["settings"]
                    enabled = str(int(mode == "stock"))
                    if any(settings[k] != enabled for k in ("DOTNET_TieredCompilation", "DOTNET_ReadyToRun")):
                        raise ValueError(d)
                    if s["remaining"] or s["permits"] != 4 or s["highWater"] > 4:
                        raise ValueError(d)
                    yield metrics(*args, s["seconds"], s["cpuMs"], s["peak"], s["loadMs"], s["firstMs"], s["success"])


def main():
    mt, boxes, maps = [], [], []
    three, six = [], []
    for row in translation(mt):
        group = six if row["workload"] == "win/m2m100" else three
        group.append(row)
    for row in tiny(LINUX / "detected", HERE / "tiny-linux.csv"):
        row["workload"] = row["workload"].replace("amd-tiny", "linux/tiny")
        three.append(row)
    six.extend(windows_tiny(maps))
    six.extend(vision(boxes, "linux", [LINUX / name / "yolo" for name in ("measured", "reverse")]))
    nine = list(vision(boxes, "win", [WIN / "yolo/batch1", WIN / "yolo/batch2", WIN / "repeat"]))
    trials = three + six + nine
    summary = aggregate(three) + aggregate(six, "012345") + aggregate(nine, "012345678")
    save(HERE / "rounds.csv", trials)
    save(HERE / "medians.csv", summary)
    save(HERE / "translation.csv", mt)
    save(HERE / "yolo.csv", boxes)
    save(HERE / "tiny-windows.csv", maps)
    print(len(trials), sum(row["n"] for row in trials))


if __name__ == "__main__":
    main()
