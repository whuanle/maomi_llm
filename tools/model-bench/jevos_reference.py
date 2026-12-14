"""Measure the upstream JevOS CPU server, explicitly outside Maomi Runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

import psutil

from download import read_json, write_json
from metrics import decision_scores, percentiles

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="G:/models/maomi-bench")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or not 0 <= args.repeats <= 1000 or not 0 <= args.limit <= 10000:
        parser.error("Invalid resource/sample bounds")
    binary = ROOT / "artifacts/community-reference/jevos/jev/jev.exe"
    # This binary is a reference tool, not a dependency of the Maomi package.
    model = Path(args.model_root).resolve() / "jevos-v4/model"
    corpus = ROOT / "artifacts/community-reference/data/decision.jsonl"
    rows = [json.loads(line) for line in corpus.read_text("utf-8").splitlines()]
    if args.limit:
        rows = rows[:args.limit]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(binary), "serve", "--model-dir", str(model), "--host", "127.0.0.1", "--port", str(port), "--threads", str(args.threads),
               "--state-cache", "0", "--warmup", "0"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": "jevos-v4", "task": "decision", "referenceOnly": True, "maomiInference": "unsupported", "status": "starting",
              "repo": "feder-cr/jev", "revision": "95575aec49b6e90a30c94fef3d59b315dd060780", "threadsRequested": args.threads,
              "settings": {"backend": "official JevOS/OpenVINO", "device": "cpu", "weightPrecision": "INT8", "stateCache": 0, "warmup": 0},
              "corpusSha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), "corpusSamples": len(rows), "predictions": [],
              "referenceBinary": read_json(ROOT / "artifacts/community-reference/jevos/SOURCE.json")}
    write_json(output, report)
    environment = os.environ.copy()
    environment.pop("JEV_API_KEY", None)
    with output.with_suffix(".server.log").open("w", encoding="utf-8") as log:
        tick = time.perf_counter()
        process = subprocess.Popen(command, stdout=log, stderr=log, env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        monitored = psutil.Process(process.pid)
        peak_rss = peak_private = 0

        def sample():
            nonlocal peak_rss, peak_private
            info = monitored.memory_info()
            peak_rss = max(peak_rss, info.rss, getattr(info, "peak_wset", 0))
            peak_private = max(peak_private, getattr(info, "private", 0))

        def infer(row):
            request = {**row["request"], "model": "jev-latest"}
            req = urllib.request.Request(url + "/v1/systemone", data=json.dumps(request, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.load(response)
                timing = response.headers.get("Server-Timing")
            answer = data["answers"]["route"]
            return {"choice": answer.get("choice"), "noul": answer.get("noul"), "score": answer.get("score"), "raw": data, "serverTiming": timing, "success": True}

        try:
            ready = False
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited: {process.returncode}")
                sample()
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        ready = response.status == 200
                    if ready:
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(.25)
            if not ready:
                raise TimeoutError("Server did not become healthy")
            report["loadMs"] = (time.perf_counter() - tick) * 1000
            for index, row in enumerate(rows):
                started = time.perf_counter()
                try:
                    result = infer(row)
                except Exception as error:
                    result = {"choice": None, "success": False, "error": str(error)}
                result.update(id=row["id"], latencyMs=(time.perf_counter() - started) * 1000)
                if index == 0:
                    report["firstInferenceMs"] = result["latencyMs"]
                report["predictions"].append(result)
                sample()
                write_json(output, report)
                print(f"jevos-v4 {index + 1}/{len(rows)} {result['latencyMs']:.1f} ms {result['success']}", flush=True)
            warm = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                infer(rows[0])
                warm.append((time.perf_counter() - started) * 1000)
                sample()
            report["warm"] = {**percentiles(warm), "requests": len(warm), "latenciesMs": warm, "throughputPerSecond": 1000 * len(warm) / sum(warm) if warm else None}
            workload = [p["latencyMs"] for p in report["predictions"][1:] if p["success"]]
            report["warmWorkload"] = {**percentiles(workload), "requests": len(workload), "throughputPerSecond": len(workload) * 1000 / sum(workload) if workload else None}
            report["quality"] = decision_scores(rows, report["predictions"])
            report["successfulSamples"] = sum(p["success"] for p in report["predictions"])
            report["status"] = "complete" if report["successfulSamples"] == len(rows) else "completed-with-failures"
        except Exception as error:
            report.update(status="failed", error=str(error))
        finally:
            if process.poll() is None:
                cpu = monitored.cpu_times()
                report.update(processCpuSeconds=cpu.user + cpu.system, peakWorkingSetBytes=peak_rss, peakPrivateBytes=peak_private)
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            report["measurementNotes"] = "Independent upstream OpenVINO INT8 reference, not Maomi or its GGUF execution. One fresh localhost-only server, state cache disabled. Load includes server startup and OpenVINO loading; first inference includes first-shape compilation. Latencies include localhost HTTP; not directly equivalent to a bare kernel timing. RSS high-water from OS, private memory sampled after requests. Quantization and framework differ from F32 JevEmbed references."
            write_json(output, report)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
