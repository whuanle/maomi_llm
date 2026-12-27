"""Recompute R8 from the paired runs and the separate compact projection trials."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
from aggregate import LAB, aggregate, save, tiny, translation, windows_tiny

ROOT = LAB / "r8"


def main():
    verified, maps, memory = [], [], []
    three, six = [], []
    for row in translation(verified, ROOT, linux_folder="mt8", memory=memory, pair_names=("candidate", "simd")):
        target = six if row["workload"] == "win/m2m100" else three
        target.append(row)
    for record in [*memory, *verified, *three, *six]:
        # The paired runner stores its two builds under blocks/ in both rounds.
        record["workload"] = record["workload"].replace("/blocks/", "/projection/")
    for row in tiny(ROOT / "linux/detected", HERE / "tiny-linux.csv"):
        row["workload"] = row["workload"].replace("amd-tiny", "linux/tiny")
        three.append(row)
    six.extend(windows_tiny(maps, ROOT / "win"))
    trials = three + six
    summary = aggregate(three) + aggregate(six, "012345")
    if len(trials) != 132 or any(row["n"] != 100 for row in trials):
        raise ValueError("Incomplete R8 run")
    save(HERE / "rounds.csv", trials)
    save(HERE / "medians.csv", summary)
    save(HERE / "translation.csv", verified)
    save(HERE / "process-memory.csv", memory)
    save(HERE / "tiny-windows.csv", maps)
    print(len(trials), sum(row["n"] for row in trials))


if __name__ == "__main__":
    main()
