"""Repeat the same requests with preset batch and thread configurations."""
import json

import psutil

from matrix import CPUS, LAB, rotate, run
from translation import REF, WEIGHTS


def ocr_variants(turn):
    for mode, engine, workers, batch in [("det", "ov", 1, 1), ("det", "ort", 2, 1),
                                         ("rec", "paddle", 1, 8)]:
        folder = LAB / mode
        args = json.loads((folder / f"{engine}-{turn}/command.json").read_bytes())["args"]
        dest = folder / f"{engine}tuned-{turn}"
        args[args.index("--out") + 1] = dest
        args[args.index("--workers") + 1] = workers
        args[args.index("--threads") + 1] = 4 // workers
        run(dest, [*args, "--batch", batch])


def translations(turn):
    for pair in ("en-zh", "zh-en"):
        folder = LAB / "translation" / f"qingyi-{pair}"
        for engine in rotate(["batch2", "ct2repeat"], turn):
            dest = folder / f"{engine}-{turn}"
            if engine == "batch2":
                run(dest, ["dotnet", LAB / "batch/Batch.dll", WEIGHTS["qingyi"],
                           LAB / f"dev-{pair}-{turn}.jsonl", REF / f"data/warmup.{pair}.jsonl",
                           dest / "results.json", 85, 8, 2])
            else:
                args = json.loads((folder / f"ct2-{turn}/command.json").read_bytes())["args"]
                args[args.index("--out") + 1] = dest
                run(dest, args)
    folder = LAB / "translation/marian-en-zh"
    for engine in rotate(["pool", "ct2repeat"], turn):
        dest = folder / f"{engine}-{turn}"
        base = "maomi" if engine == "pool" else "ct2"
        args = json.loads((folder / f"{base}-{turn}/command.json").read_bytes())["args"]
        if engine == "pool":
            args[6] = dest / "results.json"
            args[-1] = "pool"
        else:
            args[args.index("--out") + 1] = dest
        run(dest, args)


if __name__ == "__main__":
    psutil.Process().cpu_affinity(CPUS)
    for cycle in range(3):
        translations(cycle)
        ocr_variants(cycle)
