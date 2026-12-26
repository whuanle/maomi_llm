from pathlib import Path
import sys
import shutil
import psutil
import time
import csv

here = Path(__file__).resolve().parent
root = here.parents[2]
exp = root / "artifacts/r4"
sys.path.insert(0, str(here.parent))
import run  # noqa: E402


def replay(mask, tag, rounds, versions, models, modes):
    if set(versions) - {"base", "tile", "reuse", "align"} or set(modes) - {
        "query",
        "doc",
    }:
        raise ValueError((versions, modes))
    if not tag.isalnum():
        raise ValueError(tag)
    run.out = exp / tag
    run.out.mkdir(exist_ok=True)
    source = run.lab
    run.lab = exp
    for f in ["query-en.json", "doc-en.json", "warm-en.json"]:
        if (exp / f).exists() and run.digest(exp / f) != run.digest(source / f):
            raise ValueError(f"Changed input: {f}")
        if not (exp / f).exists():
            shutil.copyfile(source / f, exp / f)
    psutil.Process().cpu_affinity(
        [i for i in range(psutil.cpu_count()) if int(mask, 16) & (1 << i)]
    )
    for r in range(rounds):
        for i, m in enumerate(models):
            for j, mode in enumerate(modes):
                for v in versions[:: (-1) ** (i + j + r)]:
                    psutil.cpu_percent(percpu=True)
                    run.execute(
                        m, mode, v, 4, 8, r, mask=mask, flags=["packed"], tag="-" + tag
                    )
                    cpu = psutil.cpu_percent(percpu=True)
                    with (run.out / "system.csv").open("a", newline="") as f:
                        csv.writer(f).writerow(
                            [
                                time.strftime("%Y-%m-%dT%H:%M:%S"),
                                mask,
                                v,
                                m,
                                mode,
                                r,
                                *cpu,
                            ]
                        )


if __name__ == "__main__":
    replay(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        sys.argv[4].split(","),
        run.models[10:],
        sys.argv[5:],
    )
