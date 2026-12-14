"""Standalone data-only verifier: stdlib only; never executes oracle/helper/source code."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

CAT_SHA = "558c1b2cbb8bd339a75bb2fe25a72ffb0f001e40907d27b380206f783f35e631"
CORP_SHA = "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2"
CLIENT_SHA = "f3693c1104dda2739875619a6c69c88b9b2c51ec0d8fa2147b4b1c8d66d7f0d5"

def require(ok,message):
    if not ok:
        raise ValueError(message)

def identity(p):
    with Path(p).open("rb") as f:
        return dict(bytes=os.fstat(f.fileno()).st_size,sha256=hashlib.file_digest(f,"sha256").hexdigest())

def load(p):
    return json.loads(Path(p).read_bytes())

def prediction(r,limit=160):
    p,g,w,f = r["promptIds"],r["generatedTokenIds"],r["tokenIds"],r["forwardIds"]
    require(1 <= len(p) <= 512 and 1 <= len(g) <= limit and w == p+g and f == w[:-1],"Whole/generated/forwarded IDs")
    require(all(type(i) is int and 0 <= i < 248320 for i in w),"Model ID domain")
    require(g[-1] in (248044,248046) and not any(i in (248044,248046) for i in g[:-1]),"EOS stop boundary")
    require(r["inputCount"] == len(p) and r["sourceTokenCount"] == len(r["sourceIds"]) and r["rawSourceTokenCount"] == len(r["rawSourceIds"]) and r["generatedCount"] == len(g) and r["cacheCount"] == len(w)-1,"Frozen counts")
    require(r["forcedEosProcessorApplied"] == (len(g) == limit) and (len(g) != limit or g[-1] == 248044),"Final-slot boundedEOS")
    flattened = []
    for c in r["forwardCalls"]:
        prior = len(flattened)
        flattened.extend(c["inputIds"])
        require(c["attentionMaskLength"] == c["cacheCount"] == len(flattened),"Total-length all-ones mask/cache metadata")
        require(c["positionIds"] == [list(range(prior,len(flattened)))]*4,"Four resolved text position rows")
    require(flattened == f and len(r["greedyEvolution"]) == len(g),"EOS has no own forward")
    for n,e in enumerate(r["greedyEvolution"]):
        require(e["step"] == n+1 and e["emitted"] == g[n] and e["forcedEos"] == (n+1 == limit) and e["cacheCount"] == len(p)+n,"Greedy evolution/counts")
        require(e["emitted"] == (248044 if e["forcedEos"] else e["rawArgmax"]),"Greedy raw/forced choice")
    if "hfGenerateExact" in r:
        require(r["hfGenerateExact"] is True and r["hfForwardCalls"] == r["forwardCalls"],"HF/manual exact forwards")
        incr = r["incrementalPrefill"]
        if incr:
            prediction(dict(r,**incr,incrementalPrefill=None,hfForwardCalls=incr["forwardCalls"]),limit)
            require(r["chunkIncrementalCompleteSequenceEqual"] == (r["tokenIds"] == incr["tokenIds"]),"Complete source prefill comparison")

def schema(data):
    h = data["sourceHeader"]
    expected = data["expectedText"]|data["expectedVision"]|data["expectedMtp"]
    require(len(h) == 632 and set(h) == set(expected),"Complete source schema")
    for n,v in h.items():
        require(v["shape"] == expected[n] and v["dtype"] == "BF16" and v["data_offsets"][1]-v["data_offsets"][0] == math.prod(v["shape"])*2,"Source shape/dtype/extent")
    require(set(data["usedNeuralNames"]) == set(data["expectedText"]) and set(data["loadedButUnusedVisionNames"]) == set(data["expectedVision"]) and set(data["classOmittedMtpNames"]) == set(data["expectedMtp"]),"Explicit used/unused partition")
    require(data["tiedHeadObjectIdentity"] is True and data["classOnlyAliases"] == {"lm_head.weight":"model.language_model.embed_tokens.weight"},"Only expected tied head alias")

def controls(root):
    original = load(root/"prediction-01.json")
    source = load(root/"schema.json")
    result = []
    mutations = [("finalEOSForward",lambda r:r["forwardIds"].append(r["tokenIds"][-1])),
                 ("generatedCount",lambda r:r.update(generatedCount=r["generatedCount"]+1)),
                 ("cachedMaskLength",lambda r:r["forwardCalls"][-1].update(attentionMaskLength=1)),
                 ("outOfModelOutput",lambda r:r["tokenIds"].__setitem__(-1,248320)),
                 ("incorrectPrefillEquality",lambda r:r.update(chunkIncrementalCompleteSequenceEqual=not r["chunkIncrementalCompleteSequenceEqual"]))]
    for label,mutate in mutations:
        value = copy.deepcopy(original)
        mutate(value)
        try:
            prediction(value)
        except ValueError as e:
            result.append(dict(mutation=label,rejected=True,error=str(e)))
        else:
            raise ValueError("Mutation survived "+label)
    for label,mutate in [("hiddenUnexpectedMtp",lambda d:d["sourceHeader"].update({"mtp.hidden.weight":dict(dtype="BF16",shape=[1],data_offsets=[0,2])})),
                         ("wrongSourceDtype",lambda d:next(iter(d["sourceHeader"].values())).update(dtype="F32")),
                         ("untiedHead",lambda d:d.update(tiedHeadObjectIdentity=False))]:
        value = copy.deepcopy(source)
        mutate(value)
        try:
            schema(value)
        except ValueError as e:
            result.append(dict(mutation=label,rejected=True,error=str(e)))
        else:
            raise ValueError("Mutation survived "+label)
    print(json.dumps(dict(mutations=result,count=len(result)),sort_keys=True))

def verify(root,index_sha):
    require(identity(root/"index.json")["sha256"] == index_sha,"External reference index pin")
    index = load(root/"index.json")
    require({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == set(index["files"])|{"index.json"},"Exact reference file set")
    for rel,meta in index["files"].items():
        p = (root/rel).resolve()
        require(p.is_relative_to(root) and identity(p) == meta,"Reference payload drift "+rel)
    tools = Path(__file__).resolve().parent
    require(set(index["tools"]) == {p.name for p in tools.iterdir() if p.is_file()},"Helper set")
    for rel,meta in index["tools"].items():
        require(Path(rel).name == rel and identity(tools/rel) == meta,"Helper implementation drift "+rel)
    source = Path("G:/models/maomi-bench/index-translate-2b")
    catalog = source.parent/"translation-community-20261209.lock.json"
    require(identity(catalog)["sha256"] == CAT_SHA and identity(catalog) == index["catalog"],"External catalog pin")
    row, = [r for r in load(catalog)["models"] if r["id"] == source.name]
    require(row == index["source"] and len(row["files"]) == 10 and row["revision"] == "9bc08445315723eb9b77d1b93505915eb03c3f01","Externally pinned source row")
    for e in row["files"]:
        p = (source/e["file"]).resolve()
        require(p.is_relative_to(source.resolve()) and identity(p) == {k:e[k] for k in ("bytes","sha256")},"Original input drift")
    require(identity(tools.parents[2]/"artifacts/model-research/translation/evaluation-corpus.jsonl")["sha256"] == CORP_SHA,"External corpus pin")
    receipt = load(root/"dependency-receipt.json")
    for key,folder in receipt["roots"].items():
        folder = Path(folder)
        actual = {}
        for current,dirs,files in os.walk(folder):
            current = Path(current)
            if key == "stdlib" and current == folder:
                dirs[:] = [d for d in dirs if d.lower() != "site-packages"]
            for name in dirs:
                require(not (current/name).is_symlink() and not (current/name).is_junction(),"Linked dependency")
            for name in files:
                p = current/name
                require(not p.is_symlink(),"Linked dependency")
                actual[p.relative_to(folder).as_posix()] = identity(p)
        require(actual == receipt["trees"][key],"Full implementation tree drift "+key)
        print("Verified data-only",key,len(actual),flush=True)
    for p,meta in receipt["externalFiles"].items():
        require(identity(p) == meta,"External interpreter/DLL drift "+p)
    require(identity(Path(receipt["roots"]["source"])/"official-client.py")["sha256"] == CLIENT_SHA,"Official client external pin")
    prospect = load(root/"prospective-implementation.json")
    require(all(prospect[k] == receipt[k] for k in ("roots","trees","externalFiles")),"Prospective/final receipt implementation binding")
    for origin in (receipt["actualBeforeFirstForwardOrigins"],load(root/"actual-final-origins.json")):
        for p in list(origin["modules"].values())+origin["images"]:
            if p in receipt["externalFiles"]:
                continue
            require(any(Path(p).is_relative_to(Path(folder)) and Path(p).relative_to(Path(folder)).as_posix() in receipt["trees"][key] for key,folder in receipt["roots"].items()),"Unbound actual origin "+p)
    schema(load(root/"schema.json"))
    for n in range(1,61):
        prediction(load(root/("prediction-%02d.json"%n)))
        prediction(load(root/("limit-one-%02d.json"%n)),1)
    export = load(root/"export-manifest.json")
    require(identity(export["path"]) == export["derivedFile"] and identity(Path(export["path"]).parent/"export-manifest.json") == export["manifest"],"Derived bundle drift")
    with Path(export["path"]).open("rb") as stream:
        size, = struct.unpack("<Q",stream.read(8))
        h = json.loads(stream.read(size))
    require(set(h) == set(export["neuralTensors"])|set(export["auxiliaries"]) and not (set(h)&(set(export["excludedVisionNames"])|set(export["excludedMtpNames"]))),"Text-only derived header")
    require(load(root/"qualification.json")["nativeSupport"] is False,"Source-only scope")
    print("PASS data-only source oracle, complete sequences, environment, export and external pins",flush=True)

def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--negative-controls":
        controls(Path(sys.argv[2]))
        return
    require(len(sys.argv) == 4,"Usage: verify.py reference-directory external-index-sha256 external-verifier-sha256")
    require(identity(__file__)["sha256"] == sys.argv[3],"External verifier pin")
    verify(Path(sys.argv[1]).resolve(),sys.argv[2])

if __name__ == "__main__":
    main()
