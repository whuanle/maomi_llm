"""Hold two local-package consumers open on the same cache, then replay the input."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess

from compare import HERE, WORK, check_cache, r10, r14, reference


def cases():
    for model in r10.REFERENCE:
        for version in range(8, 12):
            for mode in (("base", "mapped") if version == 11 else ("mapped",)):
                yield model, version, mode, 2 if version == 11 else 1


def collect(args):
    check_cache(args.cache)
    records = []
    for model, version, mode, copies in cases():
        app = HERE / f"consumer/bin/Release/net{version}.0"
        with (app / r14.DLL).open("rb") as dll:
            digest = file_digest(dll, "sha256").hexdigest()
        cmd = ["dotnet", app / "Consumer.dll", args.models, model, args.source, args.cache, mode]
        processes, workers = [], []
        try:
            for _ in range(copies):
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env=dict(os.environ, **r14.ENV))
                processes.append(p)
                line = p.stdout.readline().split()
                if version < 10:
                    if line != ["REJECT", str(version)]:
                        raise ValueError(line)
                    workers.append(dict(rejected=True))
                else:
                    if line[:2] != ["READY", str(version)] or len(line) != 5:
                        raise ValueError(line)
                    workers.append(dict(sha256=line[2], privateBytes=int(line[3]), workingSet=int(line[4])))
            # Both processes have finished the first document, with their models
            # still open. Release the first before the second reuses its view.
            for p in processes:
                if version >= 10:
                    p.stdin.write("resume\n")
                    p.stdin.flush()
                if p.stdout.readline().strip() != "CLOSED" or p.wait(timeout=60):
                    raise RuntimeError("Package consumer failed")
        finally:
            for p in processes:
                p.stdin.close()
                p.stdout.close()
                if p.poll() is None:
                    p.wait(timeout=60)
        records.append(dict(model=model, version=version, mode=mode, library=digest, workers=workers))
        print(model, version, mode, workers, flush=True)
    check_cache(args.cache)
    (args.output / "sharing.json").write_bytes((json.dumps(records, indent=2) + "\n").encode())


def verify(folder, libraries):
    records = json.loads((folder / "sharing.json").read_bytes())
    ref, hashes = reference()
    for (model, version, mode, copies), row in zip(cases(), records, strict=True):
        if ((model, version, mode) != (row["model"], row["version"], row["mode"])
                or len(row["workers"]) != copies or row["library"] != libraries[str(version)]):
            raise ValueError(row)
        for w in row["workers"]:
            if version < 10:
                if w != {"rejected": True}:
                    raise ValueError(w)
                continue
            if min(w["workingSet"], w["privateBytes"]) <= 0 or w["sha256"] != hashes[r10.prefix("new", model, "first", 1, 0)][0]:
                raise ValueError(w)
        if copies == 2:
            print(model, mode, "sum of private MiB", round(sum(w["privateBytes"] for w in row["workers"]) / 2**20, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=WORK / "cache")
    p.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    p.add_argument("--source", type=Path, default=r14.WORK / "inputs")
    p.add_argument("--output", type=Path, default=HERE)
    collect(p.parse_args())
