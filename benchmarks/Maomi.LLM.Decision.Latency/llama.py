import argparse
import hashlib
import json
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("server", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument(
    "--questions", type=Path, default=Path(__file__).with_name("questions.json")
)
parser.add_argument("--cpus", nargs=4, type=int, default=[2, 4, 6, 8])
parser.add_argument("--models", nargs="+", default=["v4", "q4", "v5"])
parser.add_argument("--threads", nargs="+", type=int, choices=[1, 4], default=[4, 1])
options = parser.parse_args()
here = options.output
process = psutil.Process()

plan = json.loads(options.questions.read_text("utf8"))


def benchmark(name, threads):
    mode = "pinned"
    process.cpu_affinity(options.cpus[:threads])
    data = json.loads((here / f"maomi-{name}-{threads}-{mode}.json").read_text("utf8"))
    with (options.weights / data["file"]).open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != data.get("sha256"):
        raise ValueError(f"Missing or mismatched GGUF SHA-256 for {name}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    exe = options.server
    args = [
        str(exe),
        "-m",
        str(options.weights / data["file"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        str(threads),
        "-tb",
        str(threads),
        "-ngl",
        "0",
        "-c",
        "512",
        "--no-warmup",
        "--no-webui",
        "--parallel",
        "1",
    ]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, data=None):
        body = json.dumps(data).encode() if data else None
        req = urllib.request.Request(
            url + path, data=body, headers={"Content-Type": "application/json"}
        )
        with opener.open(req, timeout=30) as response:
            return json.load(response)

    with open(here / f"{mode}-{name}-{threads}.log", "w") as log:
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for i in range(200):
                if proc.poll() is not None:
                    raise ValueError("server exited")
                try:
                    if request("/health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError()
            tokens = {}
            for row in data["meta"]:
                ids = request(
                    "/tokenize",
                    {
                        "content": row["prompt"],
                        "add_special": False,
                        "parse_special": True,
                    },
                )["tokens"]
                if ids != row["tokens"]:
                    raise ValueError(row["id"])
                tokens[row["id"]] = ids

            def infer(id, round):
                start = time.perf_counter()
                answer = request(
                    "/completion",
                    dict(
                        prompt=tokens[id],
                        n_predict=1,
                        temperature=1.0,
                        top_k=0,
                        top_p=1.0,
                        min_p=0.0,
                        grammar='root ::= "0" | "1"',
                        n_probs=2,
                        post_sampling_probs=True,
                        cache_prompt=False,
                        seed=137,
                    ),
                )
                wall = (time.perf_counter() - start) * 1000
                t = answer["timings"]
                if t["prompt_n"] != len(tokens[id]) or t["cache_n"] != 0:
                    raise ValueError(t)
                prob = next(
                    p["prob"]
                    for p in answer["completion_probabilities"][0]["top_probs"]
                    if p["id"] == 38
                )
                return dict(
                    id=id,
                    round=round,
                    count=t["prompt_n"],
                    prob=prob,
                    ms=t["prompt_ms"],
                    wall=wall,
                    cache=t["cache_n"],
                )

            for row in plan["warmup"]:
                infer(row["id"], -1)
            records = [infer(row["id"], row["round"]) for row in data["records"]]
            (here / f"llama-{name}-{threads}-{mode}.json").write_text(
                json.dumps(
                    dict(name=name, threads=threads, file=data["file"], sha256=digest, records=records)
                ),
                encoding="utf8",
            )
            print(
                name,
                threads,
                mode,
                round(statistics.median(r["ms"] for r in records), 2),
                flush=True,
            )
        finally:
            proc.terminate()
            proc.wait(timeout=10)


for name in options.models:
    for threads in options.threads:
        benchmark(name, threads)
