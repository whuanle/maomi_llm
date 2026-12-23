"""Independently replay native QingYi token IDs using the instrumented diagnostic build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

from corpus import QINGYI, ROOT, digest
from score import audit


def verify_trace(rows, traces, *, compare_ids=False):
    for row in rows:
        diagnostic = traces[row["id"]]
        recorded = row["output"]
        if (recorded["text"] != diagnostic["result"]["Text"]
                or recorded["inputTokens"] != len(diagnostic["Source"])
                or recorded["generated"] != len(diagnostic["Ids"])
                or recorded["limit"] != diagnostic["result"]["ReachedTokenLimit"]):
            raise ValueError("Diagnostic replay differs from measured output: " + row["id"])
        if compare_ids and (recorded["sourceIds"] != diagnostic["Source"] or recorded["ids"] != diagnostic["Ids"]):
            raise ValueError("Diagnostic replay differs from baseline IDs: " + row["id"])
        recorded.update(sourceIds=diagnostic["Source"], ids=diagnostic["Ids"])


def replay(args, pair, label):
    folder = args.work.parent if label == "v5" else args.lab
    binary = folder / f"prof-{label}/build/bin/Profile/release/Profile.dll"
    corpus = ROOT / "data" / f"devtest.{pair}.jsonl"
    baseline = ROOT.parent / "acceptance" / f"qingyi.{pair}.devtest1012.b2.c8.w4.r0.{label}.json"
    save = args.out / f"replay.devtest.{pair}.{label}.json"
    if save.exists():
        previous = json.loads(save.read_bytes())["summary"]
        if previous["timedReportHash"] == digest(baseline) and (
                args.verify_saved or previous["profileHash"] == digest(binary)):
            return save
        raise ValueError("Replay provenance changed")
    if args.verify_saved:
        raise FileNotFoundError(save)
    lines = corpus.read_text(encoding="utf8").splitlines()

    def worker(cpu):
        manifest = args.work / f"{pair}.{label}.{cpu}.jsonl"
        manifest.write_text("\n".join(lines[cpu-12::4]) + "\n", encoding="utf8")
        log = manifest.with_suffix(".out")
        with log.open("wb") as output:
            subprocess.run(["dotnet", str(binary), str(args.model / "model.bin"), str(manifest), str(1 << cpu)],
                           stdout=output, env=dict(os.environ, DOTNET_TieredCompilation="0"), check=True)
        return [json.loads(line) for line in log.read_bytes().splitlines()]

    snapshot = args.work / f"{pair}.{label}.{digest(binary)}.{digest(corpus)}.json"
    if snapshot.exists():
        traces = json.loads(snapshot.read_bytes())
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            traces = {item["id"]: item for part in pool.map(worker, range(12, 16)) for item in part}
        snapshot.write_text(json.dumps(traces, ensure_ascii=False), encoding="utf8")
    if len(traces) != 1012:
        raise ValueError("Expected 1012 native diagnostic traces")
    if args.prepare_only:
        base = args.out / f"replay.devtest.{pair}.base.json"
        if base.exists():
            rows = json.loads(base.read_bytes())["results"]
            verify_trace(rows, traces, compare_ids=True)
            receipt = dict(corpus=corpus.name, corpusSha256=digest(corpus), profileHash=digest(binary),
                           baselineHash=digest(base), snapshotHash=digest(snapshot), matchingRows=len(rows))
            target = ROOT / "audit" / f"diagnostic.devtest.{pair}.{label}.json"
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        print("Prepared", pair, label, len(traces), flush=True)
        return
    report = json.loads(baseline.read_bytes())
    verify_trace(report["results"], traces)
    report["summary"].update(idsFromSeparateReplay=True, profileHash=digest(binary),
                             timedReportHash=digest(baseline))
    save.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(pair, label, len(traces), flush=True)
    return save


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, default=Path("G:/mt-lab"))
    parser.add_argument("--work", type=Path, default=Path("G:/mt-lab/ref/replay"))
    parser.add_argument("--out", type=Path, default=ROOT / "acceptance")
    parser.add_argument("--model", type=Path, default=QINGYI)
    parser.add_argument("--versions", nargs="+", default=["base", "v4"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-saved", action="store_true",
                      help="Rescore saved traces against the SHA-256 of each original timed report.")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for pair in ["en-zh", "zh-en"]:
        ct2_path = args.out / f"ct2.devtest.{pair}.b2.w4x1.c8.r0.json"
        reference = json.loads(ct2_path.read_bytes())["summary"]
        if reference["inputSha256"] != digest(ROOT / "data" / f"devtest.{pair}.jsonl"):
            raise ValueError("Reference corpus changed")
        if not args.verify_saved and any(digest(args.model / name) != sha
                                         for name, sha in reference["hashes"].items()):
            raise ValueError("QingYi model files differ from the reference run")
        paths = [replay(args, pair, label) for label in args.versions]
        if args.prepare_only:
            continue
        paths.append(ct2_path)
        assessment = audit(ROOT / "data" / f"devtest.{pair}.jsonl", paths, cycle=0)
        if any(c["mismatches"] for c in assessment["comparisons"][:-1]):
            raise ValueError(f"Token regression in {pair}")
        target = ROOT / "audit" / f"replay.devtest.{pair}.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(assessment, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print(pair, [c["differences"] for c in assessment["comparisons"]], flush=True)
