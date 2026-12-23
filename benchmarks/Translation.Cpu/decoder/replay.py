"""Recheck selected translations against the unmodified single-request decoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from batch import FAMILIES, HERE, LAB, WEIGHTS, quality_report


def replay(args):
    if args.reverse_acceptance:
        direction, split, folder = "zh-en", "devtest", "reverse-acceptance"
    elif args.reverse:
        direction, split, folder = "zh-en", "dev", "reverse"
    else:
        direction, split, folder = "en-zh", "devtest", "acceptance"
    directory = HERE / "results" / folder
    corpus = HERE.parent / f"reference/data/{split}.{direction}.jsonl"
    samples = {row["line"]: row for row in map(json.loads, corpus.read_bytes().splitlines())}
    source = quality_report(folder, f"{args.model}.{direction}.{split}{len(samples)}.c8.batch3.json")
    predictions = {row["id"]: row for row in json.loads(source.read_bytes())["results"]}
    selected = [samples[line] for line in args.lines]
    with tempfile.TemporaryDirectory(dir=LAB) as tmp:
        manifest = Path(tmp) / "replay.jsonl"
        manifest.write_text("".join(json.dumps([r["text"]]) + "\n" for r in selected), encoding="utf8")
        expected_warmup = "早上好。" if direction == "zh-en" else "Good morning."
        env = dict(os.environ, DOTNET_TieredCompilation="0", DECODER_QUEUE="0", DECODER_WARMUP=expected_warmup,
                   DECODER_DIRECTION=direction, TRANSLATION_CPU_MASK=str(args.mask))
        permits = min(2, args.mask.bit_count())
        command = ["dotnet", args.driver, FAMILIES[args.model], WEIGHTS[args.model], str(permits), "1", manifest]
        raw = subprocess.check_output(list(map(str, command)), env=env)
    metadata, warmup, *runs = map(json.loads, raw.splitlines())
    if warmup["sources"] != [expected_warmup]:
        raise ValueError(f"The selected driver did not apply the {direction} warmup.")
    metadata["driver"] = hashlib.sha256(args.driver.read_bytes()).hexdigest()
    metadata["direction"] = direction
    assembly = args.driver.parent / f"Maomi.LLM.Runtime.Translation.{FAMILIES[args.model]}.dll"
    metadata["assembly"] = hashlib.sha256(assembly.read_bytes()).hexdigest()
    for item, run in zip(selected, runs, strict=True):
        assert run["sources"] == [item["text"]]
        run["id"] = item["id"]
        base = run["outputs"][0]
        predicted = predictions[item["id"]]["output"]
        run["matches"] = (base["Ids"] == predicted["sourceIds"] + predicted["ids"]
                          and base["Prompt"] == predicted["inputTokens"]
                          and base["Text"] == predicted["text"] and base["ForcedEos"] == predicted["limit"])
        print(item["id"], run["matches"], flush=True)
    report = dict(metadata=metadata, warmup=warmup, results=runs)
    target = directory / f"{args.model}.baseline-replay.json"
    target.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    assert all(run["matches"] for run in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FAMILIES)
    parser.add_argument("lines", type=int, nargs="+")
    parser.add_argument("--mask", type=int, default=61440)
    quality = parser.add_mutually_exclusive_group()
    quality.add_argument("--reverse", action="store_true", help="Replay Chinese to English dev samples.")
    quality.add_argument("--reverse-acceptance", action="store_true", help="Replay Chinese to English devtest samples.")
    parser.add_argument("--driver", type=Path, default=LAB / "decoder/base/Decoder.dll")
    replay(parser.parse_args())
