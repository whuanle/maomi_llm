"""Repeat the original Transformers requests through the synchronous C# API on the same four CPUs."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import HERE, LAB, WEIGHTS
from report import write


def verify_output(identifier, upstream, native):
    for key in ("ids", "text", "sourceTokens", "inputTokens", "generated", "limit"):
        assert upstream[key] == native[key], (identifier, key)


def run(family, pair, scratch):
    reference = HERE / f"reference/upstream/{family}.business.{pair}.2.r0.json"
    upstream = json.loads(reference.read_bytes())
    settings = upstream["summary"]
    assert settings["cpus"] == [12, 13, 14, 15] and settings["threads"] == 4
    corpus = (HERE / f"reference/data/business.{pair}.jsonl").read_bytes()
    assert hashlib.sha256(corpus).hexdigest() == settings["inputSha256"]
    source = corpus.splitlines()
    random.Random(20261223).shuffle(source)
    warmup = (HERE / f"reference/data/warmup.{pair}.jsonl").read_bytes().splitlines()[:1]
    sample = scratch / "sample.jsonl"
    warm = scratch / "warm.jsonl"
    sample.write_bytes(b"\n".join(source[:2]) + b"\n")
    warm.write_bytes(warmup[0] + b"\n")
    target = HERE / f"decoder/results/upstream/{family}.{pair}.json"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(".tmp")
        command = ["dotnet", LAB / "pair/bin/Runner/release/Runner.dll", family, WEIGHTS[family],
                   sample, warm, temporary, "1", "1", "61440", "2", "4"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0"))
        temporary.replace(target)
    native = json.loads(target.read_bytes())
    summary = native["summary"]
    assert settings["family"] == summary["family"] == family
    assert summary["affinity"] == 61440 and summary["cores"] == 4
    assert summary["clients"] == summary["workers"] == 1
    assert summary["remainingBudget"] == 0 and summary["permitPeaks"] == [4]
    assert settings["success"] == summary["success"] == 2
    first = settings["first"]
    assert first["id"] == json.loads(warmup[0])["id"] and first["status"] == "ok"
    verify_output(first["id"], first["output"], summary["first"])
    for line, expected, actual in zip(source[:2], upstream["results"], native["results"], strict=True):
        assert json.loads(line)["id"] == expected["id"] == actual["id"]
        assert expected["status"] == actual["status"] == "ok"
        verify_output(expected["id"], expected["output"], actual["output"])
    for name, report in (("Transformers F32", upstream), ("C# BF16", native)):
        meta = report["summary"]
        yield dict(model=family, pair=pair, engine=name, sent=2, success=meta["success"],
                   ids=" ".join(r["id"] for r in report["results"]), seconds=meta["seconds"],
                   cpuMs=meta["cpuMs"], peak=meta["peak"], generated=sum(r["output"]["generated"] for r in report["results"]))


if __name__ == "__main__":
    rows = []
    psutil.Process().cpu_affinity([12, 13, 14, 15])
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        for family in ("plamo", "hunyuan", "index"):
            for pair in ("en-zh", "zh-en"):
                rows.extend(run(family, pair, Path(folder)))
                print(family, pair, rows[-1]["seconds"], flush=True)
    write("decoder/results/upstream/business.csv", rows)
