"""Compute the three-round CPU comparisons using the original output checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms"))
from audit import EMBED, LAB, aggregate, embedding, marian, save, tiny, yolo

root = LAB / "r2"
folder = Path(__file__).resolve().parent


def runs():
    vectors, translations, boxes = [], [], []
    for machine, engines in (("emb", ("base", "candidate", "ort")),
                             ("four", ("jit", "ort", "ov")),
                             ("windows", ("old-aot", "aot", "jit", "ort", "ov"))):
        for model in EMBED:
            data = root / machine / model
            for turn in "012":
                base = data / f"{engines[0]}-{turn}"
                if machine == "four":
                    base = LAB / "embedding" / model / "query4" / f"maomi-{turn}"
                for engine in engines:
                    dest = data / f"{engine}-{turn}"
                    if not (dest / "done").exists():
                        raise ValueError(dest)
                    yield embedding(model, dest, base, (machine + "/" + model, engine, turn), vectors)
    for name, group, counterpart in [("translation", "marian", "ct2"), ("yolofinal", "yolo", "ort")]:
        data = root / name / group
        for turn in "012":
            for engine in ("base", "candidate", counterpart):
                dest = data / f"{engine}-{turn}"
                base = data / f"base-{turn}"
                key = "amd/" + group, engine, turn
                if not (dest / "done").exists():
                    raise ValueError(dest)
                if group == "marian":
                    yield marian(dest, base, key, translations, filtered_base=True)
                else:
                    yield yolo(dest, base, key, boxes)
    yield from tiny(root / "detected", folder / "tiny.csv")
    save(folder / "vectors.csv", vectors)
    save(folder / "translation.csv", translations)
    save(folder / "yolo.csv", boxes)


if __name__ == "__main__":
    trials = list(runs())
    for r in trials:
        r["load_plus_first_ms"] = r["load_ms"] + r["first_ms"]
    summary = aggregate(trials)
    save(folder / "rounds.csv", trials)
    save(folder / "medians.csv", summary)
    print(len(trials), sum(r["n"] for r in trials))
