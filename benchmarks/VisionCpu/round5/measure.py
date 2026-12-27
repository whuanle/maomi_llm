"""Replay the round-four comparison, with one exclusive slot per triplet."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from round4.measure import check_boxes, check_outputs, run


def main(opts):
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
               DOTNET_ReadyToRun="1")
    proc = psutil.Process()
    # Match the original Windows run. Post-run tensor verification may
    # overlap another job's timed triplet, so keep it off the measured cores.
    proc.cpu_affinity([12, 13])
    lock = opts.lab / "formal.lock"
    out = opts.out
    out.mkdir(parents=True)
    order = ["old", "new", "ort"]
    with (out / "metrics.csv").open("x", newline="") as stream:
        writer = None
        for batch in (1, 2):
            opts.out = out / f"batch{batch}"
            opts.out.mkdir()
            for turn in range(3):
                while True:
                    try:
                        lock.mkdir()
                        break
                    except FileExistsError:
                        time.sleep(.1)
                metrics, rows = {}, {}
                try:
                    proc.cpu_affinity([0, 2, 4, 6])
                    for build in order:
                        metrics[build], rows[build] = run(opts, turn, build, env)
                finally:
                    lock.rmdir()
                    proc.cpu_affinity([12, 13])

                files = [r["File"] for r in rows["new"][:5]]
                check_outputs(opts, turn, files, env)
                metrics["new"].update(raw_exact=len(files), **check_boxes(rows))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["batch", *metrics["new"]])
                    writer.writeheader()
                for row in metrics.values():
                    writer.writerow(dict(batch=batch, **row))
                stream.flush()
                order = order[1:] + order[:1]
                time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    parser.add_argument("--data", type=Path, default=Path("G:/maomi-vision/artifacts"))
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    main(parser.parse_args())
