"""Schedule servers sequentially. One fresh process per round and concurrency."""
import argparse
import subprocess
import sys
from pathlib import Path

from run import schedule, schedule_options

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["detect", "v4", "mix", "v6", "line"], default="detect")
    p.add_argument("--new", type=Path, required=True, help="Candidate DLL")
    p.add_argument("--old", type=Path, help="Baseline DLL, optional")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clients", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--rounds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--old-clients", nargs="+", type=int)
    p.add_argument("--cpus", default="2,4,6,8")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--serial", type=Path)
    p.add_argument("--split", choices=["tune", "test"], default="test")
    p.add_argument("--det", type=Path)
    p.add_argument("--v4", type=Path)
    p.add_argument("--v6", type=Path)
    p.add_argument("--pages", type=int)
    schedule_options(p)
    a = p.parse_args()
    if a.mode in ("line", "detect") and (schedule(a) or a.pages):
        p.error("Schedule settings only apply to the page host")
    a.out.mkdir(parents=True, exist_ok=False)
    paths = []
    versions = [("old", a.old), ("new", a.new)]
    for r in a.rounds:
        reverse = -1 if r % 2 else 1
        for n in a.clients[::reverse]:
            for label, dll in versions[::reverse]:
                if dll is None or label == "old" and a.old_clients and n not in a.old_clients:
                    continue
                folder = a.out / f"{a.mode}-{label}-c{n}-r{r}"
                paths.append(folder)
                cmd = [sys.executable, HERE / "run.py", "--mode", a.mode, "--dll", dll, "--clients", str(n),
                       "--round", str(r), "--cpus", a.cpus, "--threads", str(a.threads),
                       "--split", a.split, "--out", folder]
                for key in ("det", "v4", "v6"):
                    if getattr(a, key):
                        cmd += ["--" + key, getattr(a, key)]
                if a.pages:
                    cmd += ["--pages", str(a.pages)]
                # The old DLL may be the same binary with the unchanged default schedule.
                if label == "new":
                    for key, value in schedule(a).items():
                        cmd += ["--" + key.replace("_", "-"), str(value)]
                subprocess.run(cmd, check=True)
    cmd = [sys.executable, HERE / "verify.py", "--out", a.out / "rounds.csv", *paths]
    if a.serial:
        cmd += ["--serial", a.serial]
    if schedule(a) and a.old:
        cmd += ["--compare"]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
