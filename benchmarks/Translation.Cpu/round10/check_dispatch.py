"""Run the measured binaries with JIT tracing. Require VNNI calls and matching fallback IDs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import psutil

from replay import FAMILIES


def check(folder, family):
    trial = folder / f"{family}-0/filtered"
    args = json.loads((trial / "command.json").read_bytes())
    expected = json.loads((trial / "results.json").read_bytes())
    with tempfile.TemporaryDirectory() as name:
        scratch = Path(name)
        for i in (4, 5):
            source = scratch / f"rows{i}.jsonl"
            source.write_bytes(b"\n".join(Path(args[i]).read_bytes().splitlines()[:8]))
            args[i] = str(source)
        args[6] = str(scratch / "result.json")
        args[9] = "1280"
        args[11] = "2"
        for vnni in (True, False):
            env = dict(os.environ, DOTNET_PROCESSOR_COUNT="2", DOTNET_TieredCompilation="0",
                       DOTNET_JitDisasm="*VocabularyFilter:Candidates")
            if not vnni:
                env["DOTNET_EnableAVXVNNI"] = "0"
            log = subprocess.check_output(args, env=env, stderr=subprocess.STDOUT).lower()
            obj = json.loads(Path(args[6]).read_bytes())
            s = obj["summary"]
            executed = b"vocabularyfilter:candidates" in log and b"vpdpbusd" in log
            if s["vnni"] != vnni or executed != vnni or s["assembly"] != expected["summary"]["assembly"]:
                raise ValueError(f"{family} VNNI={vnni} JIT={executed} reported={s['vnni']}")
            if s["success"] != 8 or s["remainingBudget"] or any(
                    a["output"] != b["output"] for a, b in zip(obj["results"], expected["results"][:8], strict=True)):
                raise ValueError(f"{family} output or budget mismatch")
            print(f"{family} VNNI={vnni} Candidates+VPDPBUSD={executed} exact=8/8 remaining=0", flush=True)


if __name__ == "__main__":
    psutil.Process().cpu_affinity([8, 10])
    for model in FAMILIES:
        check(Path(sys.argv[1]), model)
