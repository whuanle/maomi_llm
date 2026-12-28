"""Compare shared and per-session scheduling with the same R9 M2M100 driver."""
import json
import os
from pathlib import Path
import subprocess
import sys


def measure(root, turn, layout):
    dest = root / "scheduling" / f"{layout}-{turn}"
    dest.mkdir(parents=True)
    if os.name == "nt":
        import psutil
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        previous = root / "candidate" / f"m2m100-{turn}" / "filtered"
        command = json.loads((previous / "command.json").read_bytes())
        command[5] = str(Path(__file__).resolve().parents[2] / "Translation.Cpu/reference/data/warmup.en-zh.jsonl")
        command[6] = str(dest / "results.json")
        command[-1] = layout
    else:
        os.sched_setaffinity(0, {0, 2, 4, 6})
        previous = root / "mt9/m2m100" / f"candidate-{turn}"
        command = [str(root / "candidate/mt/Runner"), "m2m100",
                   str(root / "m2m100-418m/maomi-m2m100-f32/model.safetensors"), str(previous / "input.jsonl"),
                   str(root / "translation/data/warmup.en-zh.jsonl"), str(dest / "results.json"),
                   "8", "8", "85", "1", "4", layout]
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    with (dest / "run.log").open("w") as f:
        subprocess.run(command, env=env, check=True, stdout=f)
    summary = check(dest, previous, layout)
    print(turn, layout, summary["rate"], summary["p95"], summary["cpuMs"]/100, summary["peak"]/2**20, flush=True)


def check(dest, previous, layout):
    report = json.loads((dest / "results.json").read_bytes())
    reference = json.loads((previous / "results.json").read_bytes())
    summary = report["summary"]
    for field in ("runner", "assembly", "family", "path", "clients", "workers", "affinity", "cores", "beam", "adapter"):
        if summary[field] != reference["summary"][field]:
            raise ValueError((dest, field))
    if (summary["layout"] != layout or summary["success"] != 100 or summary["remainingBudget"]
            or max(summary["permitPeaks"]) > 4):
        raise ValueError(dest)
    for row, old in zip(report["results"], reference["results"], strict=True):
        if row["id"] != old["id"] or row["output"] != old["output"] or row["status"] != "ok":
            raise ValueError((dest, row["id"]))
    return summary


if __name__ == "__main__":
    for turn in range(3):
        order = ("default", "pool") if turn % 2 == 0 else ("pool", "default")
        for layout in order:
            measure(Path(sys.argv[1]).resolve(), turn, layout)
