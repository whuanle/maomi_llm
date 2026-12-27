"""Audit r3 paired JIT replays and retain all repetitions in the reported medians."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms"))
from audit import EMBED, LAB, aggregate, embedding, marian, save, tiny, yolo
from summarize import read_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Translation.Cpu/round11"))
from compare import FAMILIES, verify

root = LAB / "r3"
folder = Path(__file__).resolve().parent


def completed(path):
    if not (path / "done").is_file():
        raise ValueError(path)
    return path


def vectors(checks, name, model, series, engines, data_root=root, workload="query1"):
    for repeat, source in enumerate(series):
        data = data_root / source / model
        for turn in range(3):
            base = completed(data / f"base-{turn}")
            for engine in engines:
                dest = completed(data / f"{engine}-{turn}")
                key = f"{name}/{model}", engine, str(turn + 3 * repeat)
                yield embedding(model, dest, base, key, checks, input_turn=turn, workload=workload)


def compare(name, task, reference, audit, checks):
    for turn in "012":
        data = root / name / task
        base = completed(data / f"base-{turn}")
        for engine in ("base", "candidate", reference):
            dest = completed(data / f"{engine}-{turn}")
            key = "amd/" + task, engine, turn
            yield audit(dest, base, key, checks)


def windows_translation(old):
    rows = []
    for series, families in (("mtfinal", FAMILIES), ("mt-check", ("m2m100",))):
        args = argparse.Namespace(old=old, lab=LAB, out=root / series)
        for turn in range(3):
            for family in families:
                for row in verify(args, family, turn, extended=True):
                    rows.append(dict(series=series, **row))
    save(folder / "translation-windows.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, default=Path("G:/mt11/v2"), help="Round 11 translation outputs")
    args = parser.parse_args()
    checks, translations, boxes = [], [], []
    three, six = [], []
    for model in EMBED:
        for name in ("windows", "four"):
            six.extend(vectors(checks, name, model, (name, name + "-reverse"), ("base", "jit", "ort", "ov")))
        six.extend(vectors(checks, "amdfour", model, ("amdfour", "amdfour2"), ("base", "candidate", "ort")))
        if model == "multilingual-e5-small":
            six.extend(vectors(checks, "emb", model, ("emb3", "e5repeat"), ("base", "candidate", "ort")))
        else:
            three.extend(vectors(checks, "emb", model, ("emb3",), ("base", "candidate", "ort")))

    def filtered(*args):
        return marian(*args, filtered_base=True)

    three.extend(compare("mt3", "marian", "ct2", filtered, translations))
    three.extend(compare("yoloreuse", "yolo", "ort", yolo, boxes))
    three.extend(tiny(root / "measured/detected", folder / "tiny.csv"))
    trials = three + six
    for row in trials:
        row["load_plus_first_ms"] = row["load_ms"] + row["first_ms"]
    summary = aggregate(three) + aggregate(six, turns="012345")
    save(folder / "rounds.csv", trials)
    save(folder / "medians.csv", summary)
    save(folder / "vectors.csv", checks)
    save(folder / "translation.csv", translations)
    save(folder / "yolo.csv", boxes)

    tiny_rows = []
    for series in ("tiny-a", "tiny-b"):
        records = read_csv(root / series / "rounds.csv")
        pairs = {("base", "stock"), ("base", "jit"), ("new", "stock"), ("new", "jit"),
                 ("legacy", "jit"), ("reference", "ov")}
        expected = {(build, mode, turn) for build, mode in pairs for turn in "012"}
        if len(records) != len(expected) or {(r["build"], r["mode"], r["turn"]) for r in records} != expected:
            raise ValueError(series)
        tiny_rows.extend(dict(series=series, **r) for r in records)
    save(folder / "tiny-windows.csv", tiny_rows)
    windows_translation(args.old)
    print(len(trials), sum(r["n"] for r in trials), len(tiny_rows))


if __name__ == "__main__":
    main()
