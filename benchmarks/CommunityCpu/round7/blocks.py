"""Measure the decoder mirror block size with the same vocabulary packer."""
import argparse
from pathlib import Path
import sys


def compare(root):
    if sys.platform == "win32":
        import psutil
        from windows_mt import FAMILIES
        from replay import run
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        families = FAMILIES[1:]
        lab = root.parents[1]
    else:
        from linux import TRANSLATIONS, run
        families = list(TRANSLATIONS)[1:]
    for turn in range(3):
        for index, family in enumerate(families):
            builds = ["candidate", "final"]
            if (turn + index) % 2:
                builds.reverse()
            for build in builds:
                dest = root / "blocks" / family / f"{build}-{turn}"
                print(family, turn, build, flush=True)
                if sys.platform == "win32":
                    run(lab, dest, root / build, family, turn, "filtered")
                else:
                    dest.mkdir(parents=True)
                    run(family, build, turn, dest, filtered_base=True)
                (dest / "done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    lock = root.parents[1] / "formal.lock" if sys.platform == "win32" else root / "formal.lock"
    lock.mkdir()
    try:
        compare(root)
    finally:
        lock.rmdir()
