"""Check row order and outputs, then summarize round 13 process measurements."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1])
MIB = 1024 * 1024
runs = []
matches = []


def write(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


def record(platform, model, clients, cycle, version, path):
    data = json.loads(path.read_bytes())
    stats = data.get("summary", data)
    rows = data["results"]
    count = len(rows)
    if count != (100 if clients else 24) or stats.get("success", count) != count:
        raise ValueError(path)
    if version == "ct2" and (stats["ct2"] != "4.9.3" or stats["computeType"] != "float32"):
        raise ValueError(stats["ct2"])
    if clients and (stats["clients"] != clients or any(r["status"] != 200 or r["batch"] != 1 for r in rows)):
        raise ValueError(path)
    if not clients:
        workers = 1 if model == "marian" else 4
        if version == "ct2":
            if stats["clients"] != 1 or stats["workers"] != 1 or stats["intra"] != workers:
                raise ValueError(path)
        elif stats["workers"] != workers:
            raise ValueError(path)
    latencies = sorted(r["ms"] for r in rows)
    outputs = [(r["id"], r.get("output", r)["text"]) for r in rows]
    if len(dict(outputs)) != count or not all(text for _, text in outputs):
        raise ValueError(path)
    first = stats["first"]
    first_ms = stats["firstMs"] if clients == 0 else first["ms"]
    load = stats["loadMs"] if clients == 0 else stats["readyMs"]
    runs.append(dict(platform=platform, workload=model, clients=clients or 1, engine=version, cycle=cycle,
                     samples=count, rate=stats["rate"], meanMs=sum(latencies) / count,
                     p50=latencies[math.ceil(count*.5)-1], p95=latencies[math.ceil(count*.95)-1],
                     cpuMsPerRow=stats["cpuMs"]/count, peakMiB=stats["peak"]/MIB, rssMiB=stats["rss"]/MIB,
                     loadOrReadyMs=load, firstMs=first_ms, totalFirstMs=load + first_ms,
                     managedKiBPerRow=stats.get("allocated", 0)/1024/count if "allocated" in stats else "",
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return outputs, first if isinstance(first, str) else first["text"]


def compare(platform, model, clients, turn, paths):
    outputs = {v: record(platform, model, clients, turn, v, path) for v, path in paths.items()}
    reference, cold = outputs["base"]
    for version, (actual, first) in outputs.items():
        if version == "base":
            continue
        if list(dict(actual)) != list(dict(reference)):
            raise ValueError((platform, model, turn, version, "order"))
        equal = sum(a == b for a, b in zip(reference, actual))
        matches.append(dict(platform=platform, workload=model, clients=clients or 1, cycle=turn,
                            engine=version, count=len(actual), sameText=equal, sameFirst=int(cold == first)))
        if equal != len(reference) or cold != first:
            raise ValueError(matches[-1])


def api_paths(folder, engines):
    paths = {}
    for engine in engines:
        path, = (folder / engine).glob("*.json")
        paths[engine] = path
    return paths


for host in ("win", "linux"):
    lab = ROOT / host
    for turn in range(3):
        models = sorted((lab / "api").glob(f"*-{turn}"))
        if len(models) != 3:
            raise ValueError(models)
        for folder in models:
            family = folder.name.rsplit("-", 1)[0]
            engines = ["base", "candidate", "ct2"]
            if family != "marian":
                engines.extend(["serial", "pair"])
            compare(host, family, 0, turn, api_paths(folder, engines))

reverse = sorted((ROOT / "linux/zh-en").glob("*-0"))
if len(reverse) != 2:
    raise ValueError(reverse)
for folder in reverse:
    compare("linux", folder.name[:-2] + " zh-en", 0, 0, api_paths(folder, ("base", "pair", "ct2")))

for turn in range(3):
    for concurrency in (1, 8):
        compare("win", "SMALL-100 HTTP", concurrency, turn,
                {v: ROOT / "win" / f"http-{v}-{turn}-c{concurrency}.json"
                 for v in ("base", "candidate", "pair")})

group_columns = ("platform", "workload", "clients", "engine")
groups = defaultdict(list)
for row in runs:
    groups[tuple(row[k] for k in group_columns)].append(row)
summary = []
for key, rows in groups.items():
    result = dict(zip(group_columns, key))
    result.update(rounds=len(rows))
    for name in rows[0]:
        if name in group_columns or name in ("cycle", "sha256"):
            continue
        result[name] = median(r[name] for r in rows) if rows[0][name] != "" else ""
    summary.append(result)

assemblies = []
for platform in ("win", "linux"):
    for engine in ("base", "serial", "candidate", "pair"):
        folders = [ROOT / platform / engine / "mt"]
        if platform == "win" and engine != "serial":
            folders.append(ROOT / platform / f"{engine}-web/bin/Maomi.LLM.Web/release")
        for folder in folders:
            names = ["Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.M2M100.dll"]
            if folder.name == "mt":
                names.extend(["Single.dll", "Maomi.LLM.Runtime.Translation.Marian.dll"])
            else:
                names.append("Maomi.LLM.Web.dll")
            for name in names:
                path = folder / name
                assemblies.append(dict(file=path.relative_to(ROOT).as_posix(),
                                       sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
write("assemblies.csv", assemblies)
write("rounds.csv", runs)
write("medians.csv", summary)
write("texts.csv", matches)
print(len(runs), "measurements", sum(r["samples"] for r in runs), "requests")
print(len(matches), "matching output sets")
