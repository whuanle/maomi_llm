"""Check the bilingual help set and four near-limit documents. Store no text or vectors."""
import argparse
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from measure import HERE, DLL, r10
from round12 import longdocs


def cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


def hits(data, vectors):
    pairs = {}
    for q in ("zh", "en"):
        for d in ("zh", "en"):
            docs = [k for k, x in data.items() if x["role"] == "d" and x["lang"] == d]
            queries = [k for k, x in data.items() if x["role"] == "q" and x["lang"] == q]
            if len(docs) != 8 or len(queries) != 20:
                raise ValueError("Unexpected help set")
            correct = 0
            for k in queries:
                ranked = sorted(((cosine(vectors[k], vectors[t]), t) for t in docs), reverse=True)
                if ranked[0][0] > ranked[1][0] and ranked[0][1] in data[k]["rel"]:
                    correct += 1
            pairs[q + d] = correct
    return pairs


def collect(args):
    from round7 import run7
    run7.select_inputs()
    run = run7.lab.run
    raw = (run.lab / "help.json").read_bytes()
    if sha256(raw).hexdigest() != json.loads((HERE.parent / "results/corpus.json").read_bytes())["help.json"]["sha256"]:
        raise ValueError("Changed help corpus")
    data = json.loads(raw)
    report = {"assembly": sha256((args.driver.parent / DLL).read_bytes()).hexdigest()}
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        for model, (_, dim) in r10.REFERENCE.items():
            texts = longdocs.documents(run, model, r10.reference())
            for k, x in data.items():
                texts += k + "\t" + base64.b64encode(x["text"].encode()).decode() + "\n"
            (tmp / "input.tsv").write_text(texts, encoding="ascii")
            versions = []
            for mode in ("0", "1"):
                env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0", MAOMI_BENCH_JEV_INT8=mode)
                subprocess.run(["dotnet", args.driver, model, run.root / model / "model.safetensors",
                                tmp / "input.tsv", "4", "1", tmp / "tmp", "55"], env=env, check=True)
                rows = r10.rows((tmp / "tmp.csv").read_bytes())
                if [x["key"] for x in rows] != [*longdocs.KEYS, *data] or any(
                        x["truncated"] != "False" or int(x["dim"]) != dim for x in rows):
                    raise ValueError(model)
                tokens = [int(x["tokens"]) for x in rows]
                if versions and tokens != versions[0][0]:
                    raise ValueError("Token counts changed")
                blob = (tmp / "tmp.bin").read_bytes()
                vectors = dict(zip([*longdocs.KEYS, *data], struct.iter_unpack(f"<{dim}f", blob), strict=True))
                if not all(abs(math.hypot(*x) - 1) <= 1e-4 for x in vectors.values()):
                    raise ValueError("Invalid norm")
                versions.append((tokens, blob, vectors))
            boundary = len(longdocs.KEYS) * dim * 4
            (_, old, a), (_, new, b) = versions
            if old[boundary:] != new[boundary:]:
                raise ValueError("Short-text output drift")
            stat = dict(longTokens=tokens[:4], maxHelpTokens=max(tokens[4:]),
                        longCosines=[cosine(a[k], b[k]) for k in longdocs.KEYS],
                        longBase=sha256(old[:boundary]).hexdigest(), longNew=sha256(new[:boundary]).hexdigest(),
                        helpBase=sha256(old[boundary:]).hexdigest(), helpNew=sha256(new[boundary:]).hexdigest(),
                        hitsBase=hits(data, a), hitsNew=hits(data, b))
            report[model] = stat
            print(model, stat, flush=True)
    (args.output / "extra.json").write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")


def verify(folder):
    report = json.loads((folder / "extra.json").read_bytes())
    with ZipFile(HERE.parent / "round12/longdocs/records.zip") as z:
        for model in r10.REFERENCE:
            stat = report[model]
            if (stat["longTokens"] != [988, 983, 961, 989] or stat["maxHelpTokens"] >= 128
                    or stat["longBase"] != z.read(f"base/{model}-r0.sha256").decode().splitlines()[-1]
                    or len(stat["longCosines"]) != 4 or not all(.995 <= x <= 1.000000001 for x in stat["longCosines"])
                    or stat["helpBase"] != stat["helpNew"] or stat["hitsBase"] != stat["hitsNew"]
                    or set(stat["hitsBase"]) != {"zhzh", "zhen", "enzh", "enen"}):
                raise ValueError(f"Long or help mismatch: {model}")
            print(model, min(stat["longCosines"]), stat["hitsNew"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--driver", type=Path, default=HERE / "driver/bin/Release/net11.0/Driver.dll")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.run:
        collect(args)
    verify(args.output)
