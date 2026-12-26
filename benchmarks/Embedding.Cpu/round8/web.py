"""Exercise both FP32 settings through the actual local Web endpoint."""
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "artifacts/r8"
LAB = Path(os.getenv("EMBED_LAB", "G:/embed-lab"))
WEB = ROOT / "src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll"
MODELS = ("jevembed-kalm-mini", "jevembed-qwen3-0.6b")


def prepare(folder):
    for item in json.loads((ROOT / "src/Maomi.LLM.Models/catalog.json").read_bytes()):
        model = item["id"]
        if model not in MODELS:
            continue
        for f in item["files"]:
            src = LAB / "models" / model / f["path"]
            dst = folder / "models" / model / f["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.stat().st_size != f["bytes"]:
                raise ValueError(src)
            if src.drive == dst.drive:
                os.link(src, dst)
            else:
                shutil.copyfile(src, dst)
        (folder / "enabled").mkdir(exist_ok=True)
        (folder / "enabled" / model).write_text(item["revision"])


def cases(packed, default_version="base", packed_versions=None):
    for model in MODELS:
        for part in ("doc", "query"):
            version, tag = ((packed_versions or {}).get(model, "full"), "compare") if packed else (default_version, "default")
            name = f"{version}-{model}-{part}-w4c8-r0-{tag}"
            log = list(csv.DictReader((DATA / (name + ".csv")).read_text().splitlines()))
            inputs = (DATA / (name + ".tsv")).read_bytes().splitlines()[2:]
            vectors = (DATA / (name + ".bin")).read_bytes()
            for i in range(4):
                key, text = inputs[i].split(b"\t")
                row = log[i]
                if key.decode() != row["key"]:
                    raise ValueError(name)
                size = int(row["dim"]) * 4
                yield (model, base64.b64decode(text).decode(), row, vectors[i*size:(i+1)*size])


def run(folder, packed, default_version="base", packed_versions=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    secret = secrets.token_hex()
    settings = dict(os.environ, MAOMI_DATA=str(folder), MAOMI_ADMIN_KEY=secret,
                    ASPNETCORE_URLS=f"http://127.0.0.1:{port}", DOTNET_PROCESSOR_COUNT="4",
                    DOTNET_TieredCompilation="0", Logging__LogLevel__Default="Warning",
                    MAOMI_EMBEDDING_PACKED=str(int(packed)), MAOMI_EMBEDDING_CPU="4",
                    MAOMI_EMBEDDING_WORKERS="4", MAOMI_EMBEDDING_QUEUE="32",
                    MAOMI_EMBEDDING_QUEUE_MS="5000", MAOMI_EMBEDDING_MEMORY_MIB="6144")

    def request(path, payload=None):
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None,
                         {"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            if response.status != 200:
                raise RuntimeError((path, response.status, raw[:200]))
            return response.headers, json.loads(raw)
        finally:
            conn.close()

    def embed(case):
        model, text, row, expected = case
        headers, body = request("/v1/embeddings", dict(model=model, input=text))
        actual = struct.pack(f"<{row['dim']}f", *body["vector"])
        if (body["model"] != model or actual != expected or headers["X-Maomi-Tokens"] != row["tokens"]
                or headers["X-Maomi-Truncated"] != "0"):
            raise ValueError((model, row["key"], headers, actual == expected))
        return dict(model=model, key=row["key"], tokens=int(row["tokens"]), sha256=hashlib.sha256(actual).hexdigest())

    proc = subprocess.Popen(["dotnet", WEB], env=settings)
    try:
        deadline = time.monotonic() + 90
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                state = [m for m in request("/admin/models")[1] if m["id"] in MODELS]
                if len(state) == len(MODELS) and all(m["state"] == "active" for m in state):
                    break
                if any(m["state"] == "failed" for m in state):
                    raise RuntimeError(state)
            except ConnectionRefusedError:
                pass
            time.sleep(.1)
        else:
            raise RuntimeError("Web startup failed")
        with ThreadPoolExecutor(8) as pool:
            outputs = list(pool.map(embed, list(cases(packed, default_version, packed_versions))))
        cap = request("/admin/embeddings/capacity")[1]
        if cap["rejected"] or cap["expired"] or cap["submittedVectors"] != len(outputs) or cap["peakCompute"] > 4:
            raise RuntimeError(cap)
        print(f"PASS packed={packed} {len(outputs)} exact HTTP vectors")
        return dict(packed=packed, capacity=cap, results=outputs)
    finally:
        proc.terminate()
        proc.wait(timeout=30)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=DATA) as name:
        path = Path(name)
        prepare(path)
        runs = [run(path, flag) for flag in (False, True)]
        (DATA / "web.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf8")
