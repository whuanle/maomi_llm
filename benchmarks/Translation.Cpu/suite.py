"""Additional isolated workloads. Build named variants as listed in README.md."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
from run import HERE, LAB, WEIGHTS, exclusive


def invoke(*args):
    print(' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, env=dict(os.environ, DOTNET_TieredCompilation="0"))


def documents():
    out = HERE / "long"
    out.mkdir(exist_ok=True)
    for cycle in range(3):
        for build in (["base", "opt"] if cycle % 2 == 0 else ["opt", "base"]):
            file = out / f"{build}.{cycle}.json"
            if file.exists():
                continue
            with exclusive():
                invoke("dotnet", LAB / f"doc-{build}/bin/Documents/release/Documents.dll",
                       WEIGHTS["qingyi"], HERE / "reference/data", file, 4, 85)
    def content(path):
        rows = json.loads(path.read_bytes())
        assert len(rows) == 6 and all(len(x["rows"]) == 32 and x["complete"] for x in rows)
        return [(r["id"], r["output"], r["rows"]) for r in rows]
    baseline = content(out / "base.0.json")
    for path in out.glob("*.json"):
        assert content(path) == baseline, path


def checks():
    psutil.Process().cpu_affinity([12, 13, 14, 15])
    out = HERE / "validation"
    out.mkdir(exist_ok=True)
    dll = next((LAB / "test-final/bin").rglob("Maomi.LLM.QingYi.Tests.dll"))
    for mode in ("default", "EnableAVXVNNI", "EnableHWIntrinsic"):
        env = os.environ.copy()
        if mode != "default":
            env["DOTNET_" + mode] = "0"
        text = subprocess.check_output(["dotnet", dll, WEIGHTS["qingyi"].parent], env=env)
        (out / (mode + ".txt")).write_bytes(text)
        print(mode, text.decode(), flush=True)
    for mode, key in [("qingyi-mt-140m", "qingyi"), ("opus-mt-en-zh", "marian-q8_0"),
                      ("small100", "small100"), ("m2m100-418m", "m2m100"), ("plamo-3-translate-0.8b", "plamo"),
                      ("hy-mt3-1.8b", "hunyuan"), ("index-translate-2b", "index"),
                      ("stream", "marian-q8_0"), ("batch", "plamo"), ("hy-mt3-1.8b", "hunyuan-q8_0")]:
        print(mode, key, flush=True)
        text = subprocess.check_output(["dotnet", LAB / "example/bin/Examples/release/Examples.dll",
                                        mode, "--file", WEIGHTS[key]])
        (out / f"example.{mode}.{key}.txt").write_bytes(text)


def stream():
    out = HERE / "stream"
    out.mkdir(exist_ok=True)
    for key in ("marian-q8_0", "small100", "m2m100", "plamo", "hunyuan", "index"):
        path = out / (key + ".json")
        if path.exists():
            continue
        invoke("dotnet", LAB / "stream/bin/Streaming/release/Streaming.dll", key.split("-")[0],
               WEIGHTS[key], HERE / "reference/data", path, 786432)


def http():
    for version, label, flags in [
        ("web-base", "original", "--rounds 3"),
        ("web-check", "current", "--rounds 3 --lifecycle"),
        ("web-check", "steady", "--clients 32 --hz 24"),
        ("web-check", "burst", "--clients 48 --hz 80 --queue 8"),
        ("web-check", "timeout", "--clients 32 --timeout 10 --lifecycle"),
        ("web-check", "invalid", "--clients 8 --split invalid"),
        ("web-check", "no-batch", "--clients 8 --models plamo-3-translate-0.8b --count 24 --batch 1"),
        ("web-check", "dynamic", "--clients 8 --models plamo-3-translate-0.8b --count 24 --batch 3"),
    ]:
        invoke(sys.executable, "-X", "utf8", HERE / "http_bench.py", version, label, *flags.split())


def sweep():
    for flags in [
        "--versions base check --directions en-zh zh-en --split business --output features",
        "--versions base check --directions en-zh zh-en --split context --output features",
        "--versions base check --directions en-zh zh-en --split invalid --output features",
        "--versions check --clients 2 4 16 --output scale",
        "--versions check --clients 8 --workers 1 --output scale",
        "--versions check --clients 8 --workers 2 --output scale",
        "--versions base check --clients 1 --mask 1 --cores 1 --output single",
        "--versions check --clients 1 8 --mask 0 --output default",
        "--versions base check --clients 8 --beam 1 --directions en-zh zh-en --output greedy",
        "--versions check --clients 8 --beam 1 --split devtest --directions en-zh zh-en --output greedy",
    ]:
        invoke(sys.executable, HERE / "run.py", "--rounds", "1", *flags.split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["documents", "checks", "http", "sweep", "stream"])
    globals()[parser.parse_args().suite]()
