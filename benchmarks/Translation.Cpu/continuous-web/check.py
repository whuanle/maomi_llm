"""Real HTTP regression and paired measurements of the IndexTranslate opt-in."""
import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "round7")]
import http_bench as http
from audit import GOLD, manifest, require
from service_cases import abort, pending_request

MODEL = "index-translate-2b"
RUNS = [(20261227, 0), (20261227, 1), (20261228, 1), (20261228, 0)]
PER_BAND = 5
GOLD_TEXT = {r["id"]: r["output"]["text"] for r in json.loads(GOLD.read_bytes())["results"]}


@contextlib.contextmanager
def host(args, enabled, ids, batch=3, queue=32, timeout=120000):
    os.environ["MAOMI_INDEX_TRANSLATE_CONTINUOUS"] = str(enabled)
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    server = http.Server(args.build.resolve(), args.mask, timeout, queue, batch)
    try:
        server.wait(ids)
        yield server
    finally:
        server.process.terminate()
        server.process.wait(timeout=30)


def exercise(args):
    ids = [MODEL, http.QY]
    http.prepare(ids)
    short = http.samples("business")[0]
    long = max(http.samples("dev"), key=lambda r: r["refTokens"])
    other = http.samples("business", "zh-en")[2]
    with host(args, 1, ids, batch=2) as server, concurrent.futures.ThreadPoolExecutor(8) as pool:
        def send(row, model=MODEL):
            return pool.submit(server.translate, (model, row))

        expected = server.translate((MODEL, short))
        reverse = server.translate((MODEL, other))
        require(expected["status"] == reverse["status"] == 200, "serial")
        lead = send(long)
        time.sleep(.2)
        bad = send(dict(short, target="no-such-language"))
        survivor = send(other)
        require(bad.result()["status"] == 400, "invalid lane")
        fast = survivor.result()
        require(fast["text"] == reverse["text"] and fast["batch"] == 2 and not lead.done(), "early delivery")
        refill = send(short).result()
        require(refill["batch"] == 2 and refill["text"] == expected["text"], "refill")
        require(lead.result()["text"] == GOLD_TEXT[long["id"]], "long lane")
        print("PASS mixed directions, invalid lane, early delivery and refill", flush=True)

        conn = pending_request(server, long, MODEL)
        time.sleep(.2)
        peer = send(short)
        time.sleep(.4)
        abort(conn)
        require(peer.result()["text"] == expected["text"], "disconnect")
        lead = send(long)
        time.sleep(.2)
        middle = send(short, http.QY)
        time.sleep(.15)
        tail = send(short)
        require(lead.result()["batch"] == 1, "crossed FIFO head")
        qy, last = middle.result(), tail.result()
        require(qy["status"] == 200 and last["batch"] == 1 and last["text"] == expected["text"]
                and last["queueMs"] > 500, "FIFO")
        print("PASS disconnect, shared queue and model switch", flush=True)

        pending = [send(long) for _ in range(6)]
        time.sleep(.4)
        route = f"/admin/models/{MODEL}/"
        require(server.request(route + "disable", post=True)[0] == 202, "disable")
        require([p.result()["status"] for p in pending] == [409] * 6, "generation isolation")
        deadline = time.monotonic() + 30
        while server.request(route + "enable", post=True)[0] != 202:
            require(time.monotonic() < deadline, "enable")
            time.sleep(.1)
        server.wait(ids)
        require(send(short).result()["text"] == expected["text"], "reloaded")
        print("PASS disable, six old requests rejected, reload", flush=True)

        for end, status in ((180, 400), (151, 422)):
            text = "Order IDs: " + ", ".join(f"AB-{x:03d}" for x in range(100, end))
            code, _, body = server.request("/v1/translations", dict(model=MODEL, input=text, source="en", target="zh"))
            require(code == status and (status != 422 or "生成上限" in body["message"]), "prompt or output limit")
        print("PASS oversized input and generation limit", flush=True)

    # The queued foreign model prevents any later IndexTranslate job jumping the line.
    with host(args, 1, ids, queue=1, timeout=600) as server, concurrent.futures.ThreadPoolExecutor(3) as pool:
        require(server.translate((MODEL, short))["status"] == 200, "warmup")
        lead = pool.submit(server.translate, (MODEL, long))
        time.sleep(.15)
        waiting = pool.submit(server.translate, (http.QY, short))
        time.sleep(.1)
        require(server.translate((MODEL, short))["status"] == 429, "queue bound")
        require(waiting.result()["status"] == 504, "queue deadline")
        require(lead.result()["text"] == GOLD_TEXT[long["id"]], "in-flight timeout")
        print("PASS queue full, queue timeout and in-flight survivor", flush=True)

    http.prepare([MODEL])
    with host(args, 1, [MODEL], batch=1) as server:
        rows = server.measure([(MODEL, short)] * 2, 2)["results"]
        require(all(r["batch"] == 1 and r["text"] == expected["text"] for r in rows), "batch=1")
        print("PASS batch=1", flush=True)


def samples(seed):
    return [json.loads(line) for line in manifest("dev", PER_BAND, seed).splitlines()]


def audit(run, seed, enabled):
    rows = run["results"]
    require((run["seed"], run["enabled"], run["clients"]) == (seed, enabled, 8), "pairing")
    require(run["success"] == len(rows) == 5 * PER_BAND and math.isclose(run["rate"], len(rows) / run["seconds"]), "count")
    for case, row in zip(samples(seed), rows, strict=True):
        require(row["model"] == MODEL and row["id"] == case["id"] and row["status"] == 200
                and row["text"] == GOLD_TEXT[row["id"]] and 1 <= row["batch"] <= 3
                and 0 <= row["queueMs"] <= row["ms"], row["id"])


def report(folder):
    groups = [[], []]
    for seed, enabled in RUNS:
        run = json.loads((folder / f"{seed}.{enabled}.json").read_bytes())
        audit(run, seed, enabled)
        groups[enabled].append(run)
    require(len({r["mask"] for group in groups for r in group}) == 1, "affinity mismatch")
    require(len({tuple(r["assemblies"].items()) for group in groups for r in group}) == 1, "mixed builds")
    for enabled, group in enumerate(groups):
        for runs in ([group[0]], [group[1]], group):
            rows = [row for run in runs for row in run["results"]]
            n = len(rows)
            def p95(key):
                return sorted(r[key] for r in rows)[math.ceil(n * .95) - 1] / 1000
            print(enabled, n, "sent/s, p95 s, queue p95 s, CPU ms/sent, peak MiB",
                  round(n / sum(r["seconds"] for r in runs), 5), round(p95("ms"), 3),
                  round(p95("queueMs"), 3), round(sum(r["cpuMs"] for r in runs) / n, 1),
                  round(max(r["peak"] for r in runs) / 2**20))


def measure(args):
    http.prepare([MODEL])
    args.out.mkdir(parents=True, exist_ok=True)
    for seed, enabled in RUNS:
        path = args.out / f"{seed}.{enabled}.json"
        require(not path.exists(), "use an empty output directory")
        with host(args, enabled, [MODEL]) as server:
            require(sum(1 << cpu for cpu in server.stats.cpu_affinity()) == args.mask, "affinity")
            binaries = args.build / "bin/Maomi.LLM.Web/release"
            assemblies = {name: hashlib.sha256((binaries / name).read_bytes()).hexdigest() for name in (
                "Maomi.LLM.Web.dll", "Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.IndexTranslate.dll")}
            warm = [(MODEL, r) for r in http.samples("business")[:3]]
            require(server.measure(warm, 3)["success"] == 3, "warmup")
            result = server.measure([(MODEL, row) for row in samples(seed)], 8)
            result.update(seed=seed, enabled=enabled, mask=args.mask, assemblies=assemblies)
            audit(result, seed, enabled)
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            print(path.name, result["rate"], flush=True)
    report(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("test", "measure", "audit"))
    parser.add_argument("--build", type=Path, default=Path("artifacts/web"))
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--mask", type=lambda v: int(v, 0), default=0x55)
    args = parser.parse_args()
    if args.action == "audit":
        report(args.out)
    else:
        with tempfile.TemporaryDirectory(dir=args.build.resolve()) as data:
            http.ROOT = Path(data)
            (exercise if args.action == "test" else measure)(args)
