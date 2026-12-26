"""Loopback-only embedding Web lifecycle and request identity smoke test."""

import argparse
import http.client
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOCUS = "bge-small-zh-v1.5"
SECOND = "minilm-l6-v2"
SERVICE = "/v1/embeddings"
CAPACITY = "/admin/embeddings/capacity"


def exercise(call):
    def wait_for(predicate, path=CAPACITY):
        deadline = time.monotonic() + 30
        while True:
            data = call(path)[1]
            if predicate(data):
                return data
            if time.monotonic() >= deadline:
                raise TimeoutError((path, data))
            time.sleep(0.005)

    def active(data):
        return {m["id"] for m in data} == {FOCUS, SECOND}

    def request(text, model=FOCUS):
        return call(SERVICE, dict(model=model, input=text), api=True)

    def vector(result, model=FOCUS):
        status, data, headers = result
        assert status == 200 and data["model"] == model, result
        v = data["vector"]
        assert len(v) == (512 if model == FOCUS else 384)
        assert abs(math.fsum(x * x for x in v) - 1) < 1e-4
        assert float(headers["X-Maomi-Queue-Ms"]) >= 0
        return v

    wait_for(active, "/v1/models")
    assert call(CAPACITY, api=True)[0] == 401
    assert request("")[0] == request("a" * 8193)[0] == 400
    assert request("hello", "missing-model")[0] == 404
    assert request("hello", "jevos-v4")[0] == 400
    texts = ["如何取消订单？", "订单 404 的退款进度"]
    expected = [vector(request(s)) for s in texts]
    english = vector(request("cancel order", SECOND), SECOND)

    with ThreadPoolExecutor(max_workers=3) as pool:
        long = pool.submit(request, "订单" * 400)
        wait_for(lambda s: s["activeCompute"] == 1)
        pending = [pool.submit(request, s) for s in texts]
        wait_for(lambda s: s["queued"] == 2)
        status, _, headers = request("overload", SECOND)
        assert status == 429 and headers["Retry-After"] == "1"
        completed = long.result()
        vector(completed)
        assert completed[2]["X-Maomi-Truncated"] == "1"
        assert completed[2]["X-Maomi-Tokens"] == "512"
        groups = set()
        for i, future in enumerate(pending):
            result = future.result()
            assert result[2]["X-Maomi-Batch-Size"] == "2"
            groups.add(result[2]["X-Maomi-Batch-Id"])
            assert max(abs(a - b) for a, b in zip(vector(result), expected[i])) <= 1e-4
        assert len(groups) == 1

        running = pool.submit(request, "退款" * 380)
        wait_for(lambda s: s["activeCompute"] == 1)
        waiting = pool.submit(request, "waiting")
        wait_for(lambda s: s["queued"] == 1)
        assert call(f"/admin/models/{FOCUS}/disable", {})[0] == 202
        assert waiting.result()[0] == 409 and running.result()[0] in (200, 409)
        assert request("late")[0] == 409
        wait_for(lambda rows: any(m["id"] == FOCUS and m["state"] == "local" for m in rows), "/admin/models")
        assert vector(request("cancel order", SECOND), SECOND) == english
        assert call(f"/admin/models/{FOCUS}/enable", {})[0] == 202
        wait_for(active, "/v1/models")
        assert vector(request(texts[0])) == expected[0]

    for name in (FOCUS, SECOND):
        assert call(f"/admin/models/{name}/disable", {})[0] == 202
    stats = wait_for(lambda s: s["controlledBytes"] == 0 and not s["running"] and not s["queued"])
    assert stats["peakCompute"] == 1 and stats["rejected"] == 1 and stats["expired"] == 0
    print("PASS loopback, two-model queue, truncation, dynamic batch, unload, reload, memory release", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path, help="Web DLL or published native executable")
    parser.add_argument("models", type=Path, help="Catalog root with BGE zh and MiniLM")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="maomi-embedding-web-") as tmp:
        root = Path(tmp)
        (root / "enabled").mkdir()
        for name in (FOCUS, SECOND):
            shutil.copytree(args.models / name, root / "models" / name)
            (root / "enabled" / name).touch()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        admin, key = secrets.token_hex(24), secrets.token_hex(24)
        env = dict(os.environ, MAOMI_DATA=tmp, MAOMI_ADMIN_KEY=admin, MAOMI_API_KEY=key,
                   MAOMI_EMBEDDING_CPU="1", MAOMI_EMBEDDING_WORKERS="1",
                   MAOMI_EMBEDDING_QUEUE="2", MAOMI_EMBEDDING_QUEUE_MS="20000",
                   MAOMI_EMBEDDING_BATCH="8", MAOMI_EMBEDDING_BERT_THREADS="1",
                   MAOMI_EMBEDDING_PACKED="1", ASPNETCORE_URLS=f"http://127.0.0.1:{port}",
                   Logging__LogLevel__Default="Error", DOTNET_TieredCompilation="0")

        def call(path, body=None, api=False):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
            try:
                data = None if body is None else json.dumps(body)
                conn.request("GET" if body is None else "POST", path, data,
                             {"Authorization": "Bearer " + (key if api else admin), "Content-Type": "application/json"})
                res = conn.getresponse()
                raw = res.read()
                return res.status, json.loads(raw) if raw else None, res.headers
            finally:
                conn.close()

        cmd = (["dotnet"] if args.host.suffix == ".dll" else []) + [str(args.host.resolve())]
        proc = subprocess.Popen(cmd, env=env)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("Test server exited")
                try:
                    if call(CAPACITY)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError("Web server did not become ready")
            exercise(call)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
