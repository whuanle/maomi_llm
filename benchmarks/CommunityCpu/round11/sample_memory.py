"""Sample total resident memory of each isolated SMALL-100 process, including startup."""
import csv
import os
from pathlib import Path
import subprocess
import time

from holdout import ROOT, command

if os.name == "nt":
    import psutil


def sample(version):
    folder = ROOT / ("sample-" + version)
    folder.mkdir()
    family = "small100"
    args = command(version, family, folder / (family + ".json"))
    with (folder / "samples.csv").open("w", newline="") as stream, (folder / "run.log").open("wb") as log:
        writer = csv.writer(stream)
        writer.writerow(["seconds", "rss_bytes"])
        start = time.monotonic()
        with subprocess.Popen(args, stdout=log) as proc:
            if os.name == "nt":
                child = psutil.Process(proc.pid)
            else:
                statm = Path(f"/proc/{proc.pid}/statm")
                page = os.sysconf("SC_PAGE_SIZE")
            while proc.poll() is None:
                if os.name == "nt":
                    try:
                        rss = child.memory_info().rss
                    except psutil.NoSuchProcess:
                        break
                else:
                    try:
                        rss = int(statm.read_text().split()[1]) * page
                    except (ProcessLookupError, FileNotFoundError):
                        break
                if rss:
                    writer.writerow([time.monotonic() - start, rss])
                time.sleep(.1)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)
    print(version, flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        os.environ.update(DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    order = ("balanced", "tuned") if os.name == "nt" else ("tuned", "balanced")
    for version in order:
        sample(version)
