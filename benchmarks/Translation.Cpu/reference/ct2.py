"""Closed-loop CPU runner for upstream CTranslate2 with the exact QingYi INT8 export."""
import argparse
import json
import math
import os
import platform
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import psutil

from corpus import QINGYI, ROOT, SEED, digest

clock = time.perf_counter


def verified_hashes(model):
    expected = {"model.bin": "27684505978dfa1aa7f2a2dd391e7183111c5a65fb328b561b47b9c966291025",
                "config.json": "f58dee050c641f595c14d9b45fca84206ced9d5220bb71ba4b1fc3670db51e14",
                "shared_vocabulary.json": "5c51598c7c03b9959f916a798613f1f2871478711e8e2a9cd66ef7430fa25641",
                "spm.model": "566aedad5a9b2d88596f81169bd4a764fd9e50eb58295fb314a29365ce606403"}
    if any(digest(model / name) != sha for name, sha in expected.items()):
        raise ValueError("QingYi source hash mismatch")
    return expected


@contextmanager
def exclusive(path):
    if path is None:
        yield
        return
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            time.sleep(0.05)
    try:
        yield
    finally:
        path.rmdir()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").split("\n") if line]


def binary_identity(ct, process):
    extension = Path(ct._ext.__file__).resolve()
    if platform.system() == "Windows":
        return dict(assembly=digest(extension.parent / "ctranslate2.dll"))
    libraries = sorted({Path(entry.path).resolve() for entry in process.memory_maps()
                        if Path(entry.path).match("libctranslate2*.so*")})
    hashes = {str(path): digest(path) for path in [extension, *libraries]}
    # A statically linked build has only the Python extension in its process map.
    primary = libraries[0] if libraries else extension
    return dict(assembly=hashes[str(primary)], nativeBinaries=hashes)


class QingYi:
    def __init__(self, args, inter, intra):
        import ctranslate2 as ct
        import sentencepiece as sp

        self.engine = ct.Translator(str(args.model), device="cpu", compute_type="int8",
                                    inter_threads=inter, intra_threads=intra)
        self.spm = sp.SentencePieceProcessor(model_file=str(args.model / "spm.model"))
        self.vocabulary = {v: i for i, v in enumerate(json.loads(
            (args.model / "shared_vocabulary.json").read_bytes()))}
        if self.engine.compute_type != "int8_float32" or self.engine.device != "cpu":
            raise RuntimeError("Unexpected device or precision")
        if self.engine.num_translators != inter:
            raise RuntimeError("Unexpected worker count")
        self.config = dict(beam_size=args.beam, patience=1, repetition_penalty=1.05,
                           no_repeat_ngram_size=4, length_penalty=1, min_decoding_length=1,
                           max_decoding_length=160, max_input_length=0,
                           return_end_token=True, sampling_topk=1)
        self.meta = dict(family="qingyi", engine="CTranslate2", ct2=ct.__version__, spm=sp.__version__,
                         computeType=self.engine.compute_type, device=self.engine.device,
                         path=str(args.model), workers=inter, intra=intra, beam=args.beam, options=self.config)

    def translate(self, row):
        start = clock()
        src, tgt = row["source"], row["target"]
        if (src, tgt) not in (("en", "zh"), ("zh", "en")) or not row["text"].strip():
            raise ValueError("Invalid QingYi input")
        tokens = [f"<2{tgt}>", *self.spm.encode(row["text"], out_type=str)]
        # The CT2 model appends exactly one source EOS from its own config.
        if len(tokens) + 1 > 512:
            raise ValueError("Source token limit")
        before = clock()
        result = self.engine.translate_batch([tokens], **self.config)[0].hypotheses[0]
        after = clock()
        eos = bool(result and result[-1] == "</s>")
        pieces = result[:-1] if eos else result
        text = self.spm.decode(pieces).strip()
        done = clock()
        return dict(text=text, sourceTokens=len(tokens)+1, inputTokens=len(tokens)+1,
                    generated=len(pieces), limit=not eos, ids=[self.vocabulary[p] for p in pieces],
                    sourceIds=[self.vocabulary[p] for p in tokens] + [3],
                    encodeMs=1000*(before-start), translateMs=1000*(after-before), decodeMs=1000*(done-after))


class FifoGate:
    """Admit each waiting client in ticket order, allowing at most capacity active requests."""
    def __init__(self, capacity):
        self.condition = threading.Condition()
        self.available = capacity
        self.issued = 0
        self.next = 0

    def __enter__(self):
        with self.condition:
            ticket = self.issued
            self.issued += 1
            self.condition.wait_for(lambda: ticket == self.next and self.available > 0)
            self.next += 1
            self.available -= 1
            if self.available:
                self.condition.notify_all()

    def __exit__(self, *args):
        with self.condition:
            self.available += 1
            self.condition.notify_all()


def run(engine, process, rows, clients, fifo=False):
    results = [None] * len(rows)
    pending = iter(enumerate(rows))
    permits = (FifoGate if fifo else threading.BoundedSemaphore)(engine.meta["workers"])
    ready = threading.Barrier(clients + 1)
    release = threading.Event()

    def lane():
        ready.wait()
        release.wait()
        for index, row in pending:
            sent = clock()
            with permits:
                admitted = clock()
                output = None
                try:
                    output = engine.translate(row)
                    status = "limit" if output["limit"] else "ok" if output["text"] else "empty"
                except Exception as error:
                    status = f"{type(error).__name__} {error}"
            end = clock()
            results[index] = dict(id=row["id"], group=row["group"], source=row["source"],
                                  target=row["target"], chars=len(row["text"]), ms=1000*(end-sent),
                                  queueMs=1000*(admitted-sent), status=status, output=output)

    with ThreadPoolExecutor(max_workers=clients) as pool:
        jobs = [pool.submit(lane) for _ in range(clients)]
        ready.wait()
        before = {t.id: t.user_time + t.system_time for t in process.threads()}
        cpu = time.process_time()
        start = clock()
        release.set()
        for job in jobs:
            job.result()
        seconds = clock() - start
        cpu_ms = 1000*(time.process_time()-cpu)
        thread_ms = sorted((1000*(t.user_time+t.system_time-before.get(t.id, 0))
                            for t in process.threads()), reverse=True)
    mem = process.memory_info()
    peak = getattr(mem, "peak_wset", None)
    if platform.system() == "Linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    ok = sorted((r for r in results if r["status"] == "ok"), key=lambda r: r["ms"])

    def percentile(p):
        return ok[math.ceil(len(ok)*p)-1]["ms"] if ok else None

    summary = dict(**engine.meta, clients=clients, cpuMs=cpu_ms, seconds=seconds, fifo=fifo,
                   busyCores=cpu_ms/1000/seconds, count=len(rows), success=len(ok),
                   rate=len(ok)/seconds, charsPerSecond=sum(r["chars"] for r in ok)/seconds,
                   tokensPerSecond=sum(r["output"]["generated"] for r in ok)/seconds,
                   p50=percentile(.5), p95=percentile(.95), p99=percentile(.99),
                   rss=mem.rss, peak=peak,
                   threadCpuMs=[v for v in thread_ms if v > 0])
    return dict(summary=summary, results=results)


def main(args):
    process = psutil.Process()
    cpus = list(map(int, args.cpus.split(",")))
    process.cpu_affinity(cpus)
    if sorted(cpus) != sorted(process.cpu_affinity()):
        raise RuntimeError("Failed to pin requested CPUs")
    os.environ.update(OMP_NUM_THREADS=str(args.intra), MKL_NUM_THREADS=str(args.intra),
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", CT2_VERBOSE="1")
    import ctranslate2 as ct

    expected = verified_hashes(args.model)
    if args.inter * args.intra > len(cpus):
        raise ValueError("Thread budget exceeds CPU count")
    args.out.mkdir(exist_ok=True, parents=True)
    engine = None
    for cycle in args.rounds:
        for clients in args.clients:
            for pair in args.pairs:
                path = args.data / f"{args.split}.{pair}.jsonl"
                warm = read(args.data / f"warmup.{pair}.jsonl")
                rows = read(path)
                if set(r["text"] for r in warm) & set(r["text"] for r in rows):
                    raise ValueError("Overlapping warmup and measured rows")
                random.Random(SEED + cycle).shuffle(rows)
                name = f"ct2.{args.split}.{pair}.b{args.beam}.w{args.inter}x{args.intra}.c{clients}.r{cycle}.json"
                save = args.out / name
                with exclusive(args.lock):
                    if engine is None:
                        start = clock()
                        engine = QingYi(args, args.inter, args.intra)
                        engine.meta.update(loadMs=1000*(clock()-start), loaded=process.memory_info().rss,
                                           runtime=platform.python_version(), os=platform.platform(),
                                           affinity=sum(1 << c for c in cpus), cores=len(cpus), hashes=expected,
                                           **binary_identity(ct, process))
                    start = clock()
                    first = engine.translate(warm[0])
                    first_ms = 1000*(clock()-start)
                    for row in warm[1:]:
                        engine.translate(row)
                    report = run(engine, process, rows, clients, args.fifo)
                s = report["summary"]
                s.update(first=first, firstMs=first_ms, input=path.name, inputSha256=digest(path),
                         round=cycle, seed=SEED + cycle)
                save.with_suffix(".tmp").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
                save.with_suffix(".tmp").replace(save)
                print(name, s["success"], round(s["rate"], 3), round(s["busyCores"], 3),
                      "cores, P95", round(s["p95"] or 0, 1), flush=True)
                if args.lock:
                    time.sleep(.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=QINGYI)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--fifo", action="store_true")
    parser.add_argument("--cpus", default="12,13,14,15")
    parser.add_argument("--clients", type=int, nargs="+", default=[8])
    parser.add_argument("--pairs", nargs="+", default=["en-zh", "zh-en"])
    parser.add_argument("--split", default="tune")
    parser.add_argument("--inter", type=int, default=4)
    parser.add_argument("--intra", type=int, default=1)
    parser.add_argument("--beam", type=int, choices=[1, 2], default=2)
    parser.add_argument("--rounds", type=int, nargs="+", default=[0])
    main(parser.parse_args())
