"""Repeat mapping and vocabulary A/B runs using the staged binary directories."""
import json
import os
from pathlib import Path
import sys

if os.name == "nt":
    import psutil
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Translation.Cpu/round10"))
    from replay import FAMILIES, run
else:
    from linux import TRANSLATIONS, run
    FAMILIES = list(TRANSLATIONS)


def measure(root, group, versions, families, turns):
    for turn in range(turns):
        offset = turn % len(versions)
        for family in families:
            for version in versions[offset:] + versions[:offset]:
                dest = root / group / family / f"{version}-{turn}"
                if (dest / "done").is_file():
                    continue
                if os.name == "nt":
                    run(root.parent.parent, dest, root / version, family, turn, "filtered")
                else:
                    dest.mkdir(parents=True, exist_ok=True)
                    run(family, version, turn, dest, filtered_base=True)
                summary = json.loads((dest / "results.json").read_bytes())["summary"]
                if summary["success"] != 100 or summary["remainingBudget"] or summary["adapter"] != "FilteredAdapter":
                    raise ValueError(dest)
                (dest / "done").touch()
                print(group, family, version, turn, summary["rate"], flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    measure(folder, "mapping", ["base", "longview", "direct"], FAMILIES[:2], 3)
    if os.name == "nt":
        measure(folder, "ab", ["base", "tuned"], FAMILIES[::-1], 2)
    models = [FAMILIES[1]] if os.name == "nt" else [FAMILIES[1], FAMILIES[0]]
    measure(folder, "trade", ["tuned", "balanced", "resident"], models, 3)
