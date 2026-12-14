"""Development-only official llama.cpp same-GGUF/tokenizer cross-check."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=ROOT / "artifacts/jevos-reference/reference.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/jevos-reference/llama-crosscheck.json")
    args = parser.parse_args()
    executable = ROOT / "artifacts/jevos-reference/llama/llama-server.exe"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(executable), "--model", "G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf", "--host", "127.0.0.1", "--port", str(port),
               "--threads", "4", "--threads-batch", "4", "--ctx-size", "512", "--no-warmup", "--no-webui", "--parallel", "1"]

    def post(path, value):
        request = urllib.request.Request(url + path, data=json.dumps(value, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    rows = json.loads(args.reference.read_text("utf-8"))["cases"]
    results = []
    with args.output.with_suffix(".log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited {process.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.25)
            else:
                raise TimeoutError("llama-server health timeout")
            for row in rows:
                tokens = post("/tokenize", {"content": row["prompt"], "add_special": False, "parse_special": True})["tokens"]
                if tokens != row["tokens"]:
                    raise ValueError(f"Official tokenizer differs: {row['id']}")
                response = post("/completion", {"prompt": tokens, "n_predict": 1, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                                                 "grammar": 'root ::= "0" | "1"', "n_probs": 2, "post_sampling_probs": True, "cache_prompt": False, "seed": 137})
                print(row["id"], json.dumps(response.get("completion_probabilities"), ensure_ascii=False), flush=True)
                results.append({"id": row["id"], "tokensMatch": True, "referenceProbability": row["yesProbability"], "response": response})
                args.output.write_text(json.dumps({"binary": json.loads((executable.parent.parent / "llama-source.json").read_text()),
                                                  "command": command, "results": results}, ensure_ascii=False, indent=1), "utf-8")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
