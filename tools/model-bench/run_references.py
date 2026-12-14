"""Serial fresh-process model comparison. No benchmark models run concurrently."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from download import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="G:/models/maomi-bench")
    parser.add_argument("--output", default=str(ROOT / "artifacts/community-reference/results"))
    parser.add_argument("--threads", type=int, nargs="+", default=[4])
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    models = [m for m in read_json(Path(__file__).with_name("catalog.json"))["models"] if m["id"] != "pp-ocrv6-small-rec"]
    errors = []
    for threads in args.threads:
        for model in models:
            name = model["id"]
            if args.only and name not in args.only:
                continue
            path = output / f"{name}-t{threads}.json"
            if path.exists():
                prior = read_json(path)
                # Never reuse a shorter smoke test as the full comparison.
                expected = args.limit or {"translation": 56, "ocr": 24, "decision": 60}[model["task"]]
                corpus = ROOT / "artifacts/community-reference/data" / {"translation": "translation.jsonl", "ocr": "ocr.jsonl", "decision": "decision.jsonl"}[model["task"]]
                corpus_sha = hashlib.sha256(corpus.read_bytes()).hexdigest()
                if prior.get("status") == "complete" and prior.get("corpusSamples") == expected and prior.get("corpusSha256") == corpus_sha and prior.get("revision") == model["revision"] and prior.get("warm", {}).get("requests") == args.repeats:
                    continue
                if not args.retry_failed:
                    errors.append({"model": name, "threads": threads, "error": "Prior incomplete/failed report; use --retry-failed after reviewing it"})
                    continue
            environment = "jev-venv" if model["reference"] in ("jevembed", "marian", "nllb") else "venv"
            python = ROOT / f"artifacts/community-reference/{environment}/Scripts/python.exe"
            script = "jevos_reference.py" if model["reference"] == "jevos" else "reference.py"
            command = [str(python), str(Path(__file__).with_name(script)), "--model-root", args.model_root,
                       "--threads", str(threads), "--repeats", str(args.repeats), "--limit", str(args.limit), "--output", str(path)]
            if script == "reference.py":
                command += ["--model", name]
            print(f"START {name} threads={threads}", flush=True)
            started = time.monotonic()
            with path.with_suffix(".log").open("w", encoding="utf-8") as log:
                try:
                    process = subprocess.Popen(command, stdout=log, stderr=log, cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    code = process.wait(timeout=args.timeout_seconds)
                    if code:
                        errors.append({"model": name, "threads": threads, "exitCode": code, "report": str(path)})
                except subprocess.TimeoutExpired:
                    import psutil
                    parent = psutil.Process(process.pid)
                    for child in reversed(parent.children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    parent.kill()
                    process.wait()
                    prior = read_json(path) if path.exists() else {"model": name}
                    prior.update(status="timeout", timeoutSeconds=args.timeout_seconds)
                    write_json(path, prior)
                    errors.append({"model": name, "threads": threads, "error": "timeout", "report": str(path)})
            print(f"END {name} {time.monotonic() - started:.1f}s", flush=True)
            write_json(output / "reference-run-status.json", {"errors": errors})
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
