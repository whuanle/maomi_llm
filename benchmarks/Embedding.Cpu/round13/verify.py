"""Verify the round 13 timing, projection, layer and package comparisons offline."""
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import screen
import tiles
import medium
import capacity

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round12.verify import regression


def check_assemblies():
    hashes = regression(HERE, medium.r10, 262)
    with ZipFile(HERE.parent / "round12/regression.zip") as z:
        previous = json.loads(z.read("assemblies.json"))
    if hashes["oldLib"] != previous["lib"] or hashes["oldLibPackage"] != previous["libPackage"]:
        raise ValueError("Baseline package mismatch")
    for name in ("medium.zip", "tiles.zip"):
        with ZipFile(HERE / name) as z:
            for v in ("base", "new"):
                if z.read(v + ".dll.sha256").decode() != hashes[v]:
                    raise ValueError(f"Assembly mismatch: {name}")
    with ZipFile(HERE / "six.zip") as z:
        if z.read("new.dll.sha256").decode() != hashes["new"]:
            raise ValueError("Six-core assembly mismatch")


if __name__ == "__main__":
    subprocess.run([sys.executable, "-B", HERE / "profile.py"], check=True)
    screen.verify()
    medium.results.verify(HERE, False)
    medium.verify(HERE)
    capacity.verify(HERE)
    tiles.verify(HERE)
    check_assemblies()
