"""Build isolated fixed-ID probes. No changes to either source tree or to production APIs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import time
from xml.etree.ElementTree import parse
from xml.sax.saxutils import quoteattr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "artifacts/enc-run/fixed-id"
E5 = "multilingual-e5-small"
WARM = ["query-0", "unknown", "max-bound"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def patch(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError("Source changed: " + old)
    return src.replace(old, new)


def build(root, dlls, mode):
    src = root / "src/Maomi.LLM.Runtime.Embedding.Encoders"
    out = WORK / mode
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for lib in ("Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Embedding"):
        dll = dlls / (lib + ".dll")
        items.append(f'<Reference Include="{lib}" HintPath={quoteattr(str(dll))}/>')
    sources = [*src.glob("*.cs"), *(src / "Families").rglob("*.cs")]
    sources.extend(src / x.attrib["Include"] for x in parse(next(src.glob("*.csproj"))).iter("Compile"))
    for path in sources:
        if path.name == "EncoderProgram.cs":
            text = patch(path.read_text(encoding="utf-8-sig"),
                         "int n=c.Tokenizer.Encode(s.Input,ids,s.Program._options.RejectTruncation,out bool truncated,s.Ct);",
                         "int n=Probe.Ids.Length; Probe.Ids.AsSpan().CopyTo(ids); bool truncated=Probe.Truncated;")
            forward = "math.Forward(ids[..n],s.Program._observer);"
            text = patch(text, forward, "long t=System.Diagnostics.Stopwatch.GetTimestamp();" + forward +
                         "Probe.Ms=System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds;")
        elif path.name == "EncoderAdapter.cs" and mode == "fast":
            text = patch(path.read_text(encoding="utf-8-sig"), "Tokenizer=new(",
                         "long start=GC.GetAllocatedBytesForCurrentThread(); Tokenizer=new(")
            line = "Panels = new EncoderPanels(profile);"
            text = patch(text, line, line +
                         " Probe.ConstructorBytes=GC.GetAllocatedBytesForCurrentThread()-start;"
                         " Probe.PayloadBytes=Probe.ArrayCount=0;")
        elif path.name == "EncoderPanels.cs":
            line = "Volatile.Write(ref _panels[index], result);"
            text = patch(path.read_text(encoding="utf-8-sig"), line, line +
                         " Probe.PayloadBytes+=4L*result.Length; Probe.ArrayCount++;")
        else:
            items.append(f'<Compile Include={quoteattr(str(path.resolve()))}/>')
            continue
        (out / path.name).write_text(text, encoding="utf8")
        items.append(f'<Compile Include="{path.name}"/>')
    items.append(f'<Compile Include={quoteattr(str(HERE / "FixedIds.cs.in"))}/>')
    project = out / "Fixed.csproj"
    project.write_text("""<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>
        <TargetFramework>net11.0</TargetFramework><OutputType>Exe</OutputType>
        <EnableDefaultCompileItems>false</EnableDefaultCompileItems><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
        <IsAotCompatible>false</IsAotCompatible></PropertyGroup><ItemGroup>
        """ + "\n".join(items) + "</ItemGroup></Project>", encoding="utf8")
    subprocess.run(["dotnet", "build", project, "-c", "Release", "-m:1", "-p:NuGetAudit=false",
                    "-p:UseSharedCompilation=false", "-o", out / "bin"], check=True)
    return out / "bin/Fixed.dll"


def run_cs(args, dll, mode, keys):
    text = subprocess.check_output(["dotnet", dll, args.models, args.refs, mode, *keys], encoding="utf8")
    return [json.loads(x) for x in text.splitlines()]


def audit(args, dll):
    rows = run_cs(args, dll, "audit", ["query-mode"])
    for r in rows:
        h, i, layers = r["HiddenSize"], r["IntermediateSize"], r["layers"]
        ff = 3 if r["Id"].startswith("granite-") else 2
        gates = 5 if r["Id"].startswith("nomic-") else 0
        r["expectedPayload"] = 4 * (layers * (4*h*h + ff*h*i) + gates*h*i)
        r["biasReserve"] = 24 + 4 * 12 * (2 * 384 - 1) if r["Id"] == "all-mpnet-base-v2" else 0
        r["remainingAfterEstimate"] = (r["ConstantBytes"] - r["PayloadBytes"] - 24*r["ArrayCount"]
                                         - r["biasReserve"] - r["ConstructorBytes"] - r["tokenizerJsonBytes"])
        if (r["expectedPayload"] != r["PayloadBytes"] or r["ArrayCount"] != layers*(4+ff) + gates
                or r["remainingAfterEstimate"] < 0):
            raise ValueError(r)
    if len(rows) != 5:
        raise ValueError("Missing encoder profile")
    return rows


def main():
    cli = argparse.ArgumentParser()
    for name in ("base", "dlls", "models", "refs", "out"):
        cli.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    os.environ.update(DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    args.out.mkdir(exist_ok=True, parents=True)
    old = build(args.base, args.dlls, "old")
    fast = build(ROOT, args.dlls, "fast")
    for entry in json.loads((HERE / "receipts.json").read_text(encoding="utf8"))["reference"]:
        src = args.refs / entry["file"]
        if digest(src) != entry["sha256"]:
            raise ValueError(src)
        for asset in json.loads(src.read_text(encoding="utf8"))["model"]["files"]:
            if asset["path"] in ("model.safetensors", "config.json", "tokenizer.json"):
                path = args.models / src.stem / asset["path"]
                if digest(path) != asset["sha256"]:
                    raise ValueError(path)
    data = audit(args, fast)
    (args.out / "panels.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    if not args.audit_only:
        run(args, {"old": old, "fast": fast})

def compare(x, y):
    n = math.sqrt(sum(a*a for a in x))
    cosine = sum(a*b for a, b in zip(x, y, strict=True)) / (n * math.sqrt(sum(a*a for a in y)))
    delta = [abs(a-b) for a, b in zip(x, y)]
    if not (max(delta) <= 1e-4 and abs(n-1) <= 1e-5 and cosine >= .99999):
        raise ValueError((max(delta), n, cosine))
    return max(delta), statistics.mean(delta), cosine, n


def run(args, dlls):
    import torch
    import transformers
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = transformers.AutoModel.from_pretrained(args.models / E5, local_files_only=True, trust_remote_code=False,
                                                   attn_implementation="eager", dtype=torch.float32).float().cpu().eval()
    src = args.refs / (E5 + ".json")
    fixture = json.loads(src.read_text(encoding="utf8"))
    records = {r["key"]: r for r in fixture["records"]}

    @torch.inference_mode()
    def pytorch(key):
        ids = torch.tensor([records[key]["ids"]])
        mask = torch.ones_like(ids)
        tick = time.perf_counter_ns()
        h = model(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        v = torch.nn.functional.normalize(h.sum(dim=1)/h.shape[1], p=2, dim=1)
        ms = (time.perf_counter_ns()-tick)/1e6
        return dict(key=key, ms=ms, vector=v[0].tolist())

    raw = []
    vectors = {}
    summary = dict(torch=torch.__version__, transformers=transformers.__version__, referenceSha256=digest(src),
                   probeSha256={k:digest(v) for k,v in dlls.items()},
                   sharedDllSha256={f.name:digest(f) for f in args.dlls.glob("*.dll")
                                    if f.name in ("Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Embedding.dll")},
                   warm=WARM, timings={}, metrics={})
    modes = ["old", "fast", "torch"]
    for iteration in range(3):
        keys = list(records)
        random.Random(421+iteration).shuffle(keys)
        for mode in modes[iteration:]+modes[:iteration]:
            print(iteration, mode, flush=True)
            ordered = WARM + keys
            rows = ([pytorch(k) for k in ordered] if mode=="torch"
                    else run_cs(args, dlls[mode], mode, ordered))
            if [x["key"] for x in rows] != ordered:
                raise ValueError("Unexpected request order")
            for seq, row in enumerate(rows[len(WARM):]):
                key = row["key"]
                record = records[key]
                payload = struct.pack("<384f", *row["vector"])
                vector = struct.unpack("<384f", payload)
                if vector != vectors.setdefault((mode, key), vector):
                    raise ValueError(f"Unstable result: {mode} {key}")
                maximum, mean, cos, norm = compare(vector, record["vector"])
                ids = record["ids"]
                raw.append(dict(round=iteration+1, mode=mode, seq=seq, key=key, n=len(ids), ms=row["ms"],
                                maxAbs=maximum, meanAbs=mean, cosine=cos, norm=norm,
                                idSha256=hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest(),
                                f32Sha256=hashlib.sha256(payload).hexdigest()))
    for mode in modes:
        ranks = [sorted(range(8), key=lambda d: (-sum(a*b for a,b in zip(vectors[mode,f"query-{q}"],
                  vectors[mode,f"doc-{d}"])),d)) for q in range(8)]
        if ranks != fixture["retrievalRankings"]:
            raise ValueError("Ranking drift: "+mode)
        summary["timings"][mode] = {}
        for group, low, high in (("short",2,36),("long",512,512)):
            times = [r["ms"] for r in raw if r["mode"]==mode and low<=r["n"]<=high]
            summary["timings"][mode][group] = dict(n=len(times), medianMs=statistics.median(times),
                                                  meanMs=statistics.mean(times), minMs=min(times), maxMs=max(times))
    for a,b in [(m,"fixture") for m in modes]+[("fast","old"),("fast","torch")]:
        values = [compare(vectors[a,key], rec["vector"] if b=="fixture" else vectors[b,key])
                  for key,rec in records.items()]
        summary["metrics"][a+"-vs-"+b] = dict(n=len(values), maxAbs=max(v[0] for v in values),
            meanAbs=statistics.mean(v[1] for v in values), minCosine=min(v[2] for v in values),
            maxNormError=max(abs(v[3]-1) for v in values))
    with (args.out / "fixed-ids.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw)
    (args.out / "fixed-ids.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
