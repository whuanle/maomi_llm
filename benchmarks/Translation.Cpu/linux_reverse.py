"""Replay all FLORES Chinese-to-English held-out inputs with the native Linux decoder."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess

from batch_result import normalize
from ct2 import exclusive
from linux_models import FAMILIES, ROOT, weight


def replay(model):
    target = Path("out/reverse-acceptance") / f"{model}.zh-en.devtest1012.c8.batch3.json"
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    samples = Path("data/devtest.zh-en.jsonl").read_bytes().splitlines()
    assert len(samples) == 1012 and len({json.loads(s)["id"] for s in samples}) == 1012
    random.Random(20261223).shuffle(samples)
    manifest = Path("reverse.jsonl")
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    driver = Path("batch/Decoder")
    env = dict(os.environ, DECODER_QUEUE="1", DECODER_CLIENTS="8", DECODER_DIRECTION="zh-en",
               DECODER_WARMUP_FILE="data/warmup.zh-en.jsonl", TRANSLATION_CPU_MASK="15",
               DECODER_CHECKPOINT=str(ROOT / f"{model}.zh-en.progress.jsonl"), DOTNET_TieredCompilation="0")
    print("Starting", model, flush=True)
    raw = subprocess.check_output([driver, FAMILIES[model], weight(model), "4", "1", manifest], env=env)
    data = normalize(raw, 8, 0, driver, FAMILIES[model], manifest, samples)
    assert len(data["results"]) == 1012 and all(r["source"] == "zh" for r in data["results"])
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    temp.replace(target)
    print(target.name, data["summary"]["success"], data["summary"]["seconds"], flush=True)


def multilingual():
    # Quality-only process. Reserve the other four physical cores independently.
    os.sched_setaffinity(0, {4, 5, 6, 7})
    samples = Path("data/devtest.zh-en.jsonl").read_bytes().splitlines()
    assert len(samples) == 1012
    random.Random(20261223).shuffle(samples)
    manifest = Path("reverse-418m.jsonl")
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    folder = Path("out/multilingual")
    folder.mkdir(exist_ok=True, parents=True)
    id_order = [json.loads(s)["id"] for s in samples]
    for tag, build in (("check", "release"), ("base", "base")):
        target = folder / f"m2m100.zh-en.devtest.{tag}.json"
        if not target.exists():
            temp = target.with_suffix(".tmp")
            print("Starting", target.name, flush=True)
            subprocess.run([f"./{build}/Runner", "m2m100", weight("m2m100"), manifest,
                            "data/warmup.zh-en.jsonl", temp, "8", "4", "240", "1", "4"],
                           env=dict(os.environ, DOTNET_TieredCompilation="0"), check=True, stdout=subprocess.DEVNULL)
            temp.replace(target)
        report = json.loads(target.read_bytes())
        assert id_order == [r["id"] for r in report["results"]]
        assert report["summary"]["remainingBudget"] == 0
        print(target.name, report["summary"]["success"], report["summary"]["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m2m100", action="store_true")
    os.chdir(ROOT)
    if parser.parse_args().m2m100:
        multilingual()
    else:
        os.sched_setaffinity(0, {0, 1, 2, 3})
        for name in ("hunyuan", "index"):
            with exclusive(Path("formal.lock")):
                replay(name)
