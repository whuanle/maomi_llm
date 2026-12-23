"""Confirm the selected CT2 row layout on both full Linux holdouts."""
import json
import os
from pathlib import Path
import subprocess
import sys

from ct2 import exclusive

os.chdir(Path(__file__).resolve().parent)
out = Path("out/batched")
best = json.loads((out / "selection.json").read_bytes())["bestBatch"]["config"]
with exclusive(Path("formal.lock")):
    subprocess.run([sys.executable, "-B", "batch_ct2.py", "--model", "qingyi", "--out", out,
                    "--split", "devtest", "--cpus", "0,1,2,3", "--config", *map(str, best)], check=True)
