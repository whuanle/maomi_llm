"""Recompute the paired query and document results from individual inference outputs."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round3"))
from aggregate import EMBED, LAB, aggregate, save, vectors

sys.path.insert(0, str(HERE.parents[1] / "Embedding.Cpu/round21"))
from measure import check, summarize

ROOT = LAB / "r4/final"
SERIES = {
    "windows": ("base", "jit", "ort", "ov"),
    "four": ("base", "jit", "ort", "ov"),
    "amd": ("base", "candidate", "ort"),
    "amdfour": ("base", "candidate", "ort"),
    "amddoc": ("base", "candidate", "ort"),
    "windoc": ("base", "jit", "ort", "ov"),
}


def comparisons(rows, medians):
    for current in medians:
        if current["engine"] not in ("candidate", "jit"):
            continue
        group = current["workload"]
        by_engine = {row["engine"]: row for row in medians if row["workload"] == group}
        references = [row for engine, row in by_engine.items() if engine in ("ort", "ov")]
        fastest = max(references, key=lambda row: row["rate"])
        trials = {(row["engine"], row["turn"]): row for row in rows if row["workload"] == group}
        wins = sum(trials[current["engine"], turn]["rate"] >
                   max(trials[ref["engine"], turn]["rate"] for ref in references) for turn in "012345")
        pair = dict(workload=group, fastest=fastest["engine"], wins=wins,
                    rate_vs_base=current["rate"] / by_engine["base"]["rate"],
                    rate_vs_fastest=current["rate"] / fastest["rate"])
        for key in ("p95_ms", "cpu_ms", "peak_MiB", "load_plus_first_ms"):
            pair[key + "_vs_fastest"] = current[key] - fastest[key]
            pair[key + "_vs_best"] = current[key] - min(ref[key] for ref in references)
        yield pair


def paired_runs():
    checks, rows = [], []
    for name, engines in SERIES.items():
        workload = "doc4" if name.endswith("doc") else "query4" if name.endswith("four") else "query1"
        models = [EMBED[i] for i in (5, 1, 3)] if workload == "doc4" else EMBED
        for model in models:
            rows.extend(vectors(checks, name, model, (name, name + "-reverse"), engines, ROOT, workload))
    for row in rows:
        row["load_plus_first_ms"] = row["load_ms"] + row["first_ms"]
    medians = aggregate(rows, turns="012345")
    save(HERE / "medians.csv", medians)
    save(HERE / "pairs.csv", list(comparisons(rows, medians)))
    save(HERE / "rounds.csv", rows)
    save(HERE / "vectors.csv", checks)
    print(len(rows), "paired runs,", sum(r["n"] for r in rows), "requests")


def documents():
    rows = []
    for repeat, name in enumerate(("doc", "doc-reverse")):
        for index in (5, 1, 3):
            model = EMBED[index]
            for turn in range(3):
                reference = {}
                for version in ("base", "new"):
                    target = ROOT / name / model / "doc4" / f"{version}-{turn}"
                    row = check(target, reference, "doc4", model, turn + 3 * repeat, version)
                    rows.append(row)
    save(HERE / "documents.csv", rows)
    save(HERE / "document-medians.csv", summarize(rows))
    print(len(rows), "document runs,", sum(r["count"] for r in rows), "requests")


def fingerprints():
    original = {}
    for line in (HERE.parent / "round3/binaries.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith(("linux/candidate/embed/", "windows/r3/emb23/trial3/")):
            original[name.replace("candidate/embed", "base/embed").replace("r3/emb23/trial3", "base")] = digest
    folders = {
        "linux/base/embed": LAB / "r3/pub",
        "linux/candidate/embed": ROOT / "pub",
        "windows/base": LAB / "r3/emb23/trial3",
        "windows/jit": ROOT / "win",
    }
    hashes = {}
    for key, folder in folders.items():
        for file in [folder / "Embedding.Cpu.dll", *folder.glob("Maomi.*.dll")]:
            with file.open("rb") as stream:
                hashes[f"{key}/{file.name}"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not original or any(hashes.get(k) != v for k, v in original.items()):
        raise ValueError("Baseline binaries differ from round 3")
    (HERE / "binaries.sha256").write_text(
        "".join(f"{digest}  {key}\n" for key, digest in sorted(hashes.items())), encoding="utf8", newline="\n")


if __name__ == "__main__":
    fingerprints()
    paired_runs()
    documents()
