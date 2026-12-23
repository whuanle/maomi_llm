"""Unpack verified CPython 3.12 CPU wheels into three private Linux import directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from urllib.request import urlopen
import zipfile


def fetch(folder, manifest):
    for row in json.loads(manifest.read_bytes()):
        name = row["filename"]
        if row["group"] not in ("main", "plamo", "modern") or Path(name).name != name:
            raise ValueError("Unexpected wheel path")
        destination = folder / "wheels" / row["group"] / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            with destination.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]:
                    continue
        package, version = name.split("-")[:2]
        if package == "torch":
            url = "https://download-r2.pytorch.org/whl/cpu/" + quote(name)
        else:
            with urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=60) as response:
                files = json.load(response)["urls"]
            url = next(item["url"] for item in files if item["filename"] == name)
        pending = destination.with_suffix(".tmp")
        with urlopen(url, timeout=120) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with pending.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("Invalid wheel: " + name)
        pending.replace(destination)


def unpack(folder, manifest):
    for row in json.loads(manifest.read_bytes()):
        filename = row["filename"]
        group = row["group"]
        if group not in ("main", "plamo", "modern") or Path(filename).name != filename:
            raise ValueError("Unexpected wheel path")
        wheel = folder / "wheels" / group / filename
        with wheel.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("Wheel changed: " + filename)
        target = folder / "lib" / group
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                if not (target / name).resolve().is_relative_to(target.resolve()):
                    raise ValueError("Outside wheel directory: " + name)
            archive.extractall(target)
        print(group, filename, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("hf-linux-wheels.json"))
    parser.add_argument("--fetch-only", action="store_true", help="Fetch wheels on a connected staging host")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.fetch_only:
        fetch(work / "hf", args.manifest)
        raise SystemExit
    os.sched_setaffinity(0, range(4))
    lock = work / "formal.lock"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(.25)
    try:
        unpack(work / "hf", args.manifest)
    finally:
        lock.rmdir()
