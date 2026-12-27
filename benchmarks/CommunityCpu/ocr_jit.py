"""Control for ReadyToRun and tiering on the identical OCR inputs and runner."""
import json
import psutil

from matrix import CPUS, LAB, rotate, run

psutil.Process().cpu_affinity(CPUS)
for turn in range(4):
    for mode in ("rec", "det"):
        control = LAB / mode / f"maomi-{turn}"
        original = json.loads((control / "command.json").read_bytes())
        for variant in rotate(["jit", "stock"], turn):
            dest = LAB / mode / f"{variant}-{turn}"
            args = original["args"]
            args[5] = dest
            options = {"DOTNET_ReadyToRun": "0"} if variant == "jit" else {
                "DOTNET_ReadyToRun": "1", "DOTNET_TieredCompilation": "1"}
            run(dest, args, **original["overrides"], **options)
            print(json.loads((dest / "summary.json").read_bytes())["rate"], flush=True)
