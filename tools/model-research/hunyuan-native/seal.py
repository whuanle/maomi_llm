"""Seal the independent Hunyuan source reference and verify it without running inference."""
from common import (CATALOG, CORPUS, EOS, EXACT, LIMIT, MODERN, NATIVE, OUT, RESEARCH, REF, SOURCE, TOOLS, TOL, WHEEL_SHA,
                    check, digest, identity, jsonload, lock, write_json)
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile
import numpy as np


def validate_rows():
    pred = jsonload(REF/"predictions.json")
    corpus = [json.loads(line) for line in CORPUS.read_bytes().splitlines()]
    main = pred["translations"]
    extra = pred["multilingualParityOnly"]
    check(len(main) == len(corpus) == 56 and len(extra) == 4 and pred["corpus"] == identity(CORPUS), "Corpus binding")
    for original,row in zip(corpus,main,strict=True):
        check(all(row[k] == v for k,v in original.items()) and row["sourceLanguage"] == "en" and
              row["targetLanguage"] == "zh", "Original truth/identity/language changed")
    check([(r["sourceLanguage"],r["targetLanguage"]) for r in extra] == [("zh",t) for t in ("en","ja","fr","de")]
          and all(r["source"] == corpus[-1]["reference"] and "reference" not in r for r in extra), "Extra parity samples")
    for r in [*main,*extra,pred["forcedEosLimitOne"]]:
        p,g,full = r["promptIds"],r["generatedTokenIds"],r["tokenIds"]
        check(full == p+g and full[:-1] == r["forwardIds"] and r["inputCount"] == len(p) <= 512 and
              r["generatedCount"] == len(g) <= LIMIT and len(g) >= 1 and g[-1] == EOS and EOS not in g[:-1]
              and r["sourceTokenCount"] == len(r["sourceIds"]) and r["cacheCount"] == len(full)-1 and
              r["hfGenerateExact"] is True, "Incomplete source generation/caches")
    checks = [dict(id=r["id"],checks={t:t in r["output"] for t in r["checks"]}) for r in main if r["checks"]]
    check(len(checks) == 8 and pred["boundaryChecks"] == checks, "Boundary checks")
    inputs = []
    for r in [*main,*extra,pred["forcedEosLimitOne"]]:
        def utf8(s):
            blob = s.encode("utf8")
            return dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
        inputs.append(dict(id=r.get("id"),sourceLanguage=r["sourceLanguage"],targetLanguage=r["targetLanguage"],
                           rawSourceUtf8=utf8(r["source"]),formattedPromptUtf8=utf8(r["prompt"])))
    write_json(REF/"request-identities.json",dict(encoding="UTF-8 without BOM",inputs=inputs))
    return dict(exactSequences=60,maxNewTokens=LIMIT,numericMaxAbsGate=TOL,sequenceExactGate=EXACT,
                sacreBLEU_zh_48=pred["sacreBLEU_zh_48"],chrF_48=pred["chrF_48"],
                passingBoundaryRows=sum(all(r["checks"].values()) for r in checks))


def validate_numeric():
    numeric = jsonload(REF/"numeric.json")
    check(numeric["maxAbsGate"] == TOL and len(numeric["checkpoints"]) == 43 and
          0 <= numeric["fullPrefixMaxAbs"] <= TOL,"Numeric fixture count, gate or cache difference")
    for row in numeric["checkpoints"].values():
        path = REF/"numeric"/row["file"]
        check(path.parent == REF/"numeric" and identity(path) == {k:row[k] for k in ("bytes","sha256")}
              and row["dtype"] == "F32_LE","Numeric digest/dtype")
        a = np.fromfile(path,dtype="<f4").reshape(row["shape"])
        check(bool(np.isfinite(a).all()),"Nonfinite numeric payload")
    return dict(checkpointCount=len(numeric["checkpoints"]),cachedFullPrefixMaxAbs=numeric["fullPrefixMaxAbs"])


def checked_runs():
    runs = {}
    for run in sorted((OUT/"runs").iterdir()):
        if not run.is_dir():
            continue
        cmd = jsonload(run/"command.json")
        stage = Path(cmd["command"][3]).stem
        if stage == "seal":
            continue
        status = jsonload(run/"result.json")
        for n,expected in status["files"].items():
            check(identity(run/n) == expected,"Stage log changed")
        runs[run.name] = dict(stage=stage,exitCode=status["exitCode"],
                              files={n:identity(run/n) for n in ("command.json","result.json","stdout.log","stderr.log")})
    check(all(any(r["stage"] == stage and r["exitCode"] == 0 for r in runs.values())
              for stage in ("predictions","fixtures","codec_bounds","export","qualification")), "Missing successful stage")
    return runs


def payloads(root):
    return {p.relative_to(root).as_posix():identity(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != REF/"index.json"}


def runtime_evidence():
    import torch
    from safetensors import _safetensors_rust
    wheel = RESEARCH/"transformers-5.6.0-py3-none-any.whl"
    check(digest(wheel) == WHEEL_SHA,"Source runtime wheel")
    modules = ["models/hunyuan_v1_dense/modeling_hunyuan_v1_dense.py",
               "models/hunyuan_v1_dense/configuration_hunyuan_v1_dense.py","generation/utils.py",
               "generation/logits_process.py","generation/configuration_utils.py","cache_utils.py",
               "masking_utils.py","modeling_rope_utils.py","modeling_utils.py","tokenization_utils_base.py",
               "tokenization_utils_tokenizers.py","utils/chat_template_utils.py"]
    native = [Path(torch._C.__file__),Path(_safetensors_rust.__file__)]
    native += sorted((Path(torch.__file__).parent/"lib").glob("*.dll"))
    paths = native.copy()
    with zipfile.ZipFile(wheel) as archive:
        for name in modules:
            path = MODERN/"transformers"/name
            check(path.read_bytes() == archive.read("transformers/"+name),"Runtime file differs from pinned wheel: "+name)
            paths.append(path)
    versions = {dist:importlib.metadata.version(dist) for dist in (
        "torch","transformers","tokenizers","huggingface_hub","numpy","safetensors","sacrebleu","jinja2","regex")}
    write_json(REF/"runtime-provenance.json",dict(distributions=versions,executable=identity(Path(sys.executable)),
               numericalAndContainerBinaries={str(p):identity(p) for p in native},wheelVerifiedPythonModules=modules))
    return [*paths,Path(sys.executable)]


def native_inventory():
    check({p.name for p in NATIVE.iterdir()} == {"model.safetensors","config.json","export-manifest.json"},
          "Unexpected native file, publication lock or incomplete staging directory")


def build():
    src = lock()
    native_inventory()
    check(not list(OUT.glob(".snapshot-*")) and not list(OUT.glob(".controls-*")), "Incomplete temporary source stage")
    native = jsonload(NATIVE/"export-manifest.json")
    check(digest(NATIVE/"export-manifest.json") == digest(REF/"export-manifest.json"),"Native manifest differs")
    check(identity(NATIVE/"model.safetensors") == native["model"] and identity(NATIVE/"config.json") ==
          native["config"] and native["neuralTensorCount"] == 354 and native["auxiliaryTensorCount"] == 6 and
          all(r["sourceSha256"] == r["sha256"] for r in native["tensors"].values() if r["dtype"]=="BF16"),
          "Native export differs")
    records = jsonload(REF/"qualification.json")
    check(len(records["optimizedNegativeControls"]) == 10 and len(jsonload(REF/"bundle-publication-controls.json")["passed"]) == 5 and
          all(identity(NATIVE/name) == data for name,data in records["fullExportReplay"].items()),"Replay/negative controls")
    env = jsonload(REF/"environment.json")
    check(env["numericMaxAbs"] == TOL and env["exactCompleteSequence"] == EXACT and env["source"] == src and
          env["threads"] == 2 and env["interop_threads"] == 1 and env["matmul_precision"] == "highest","Reference provenance")
    codec = jsonload(REF/"tokenizer-golden.json")
    check(codec["sharedOutputPairCount"] == 0 and len(codec["missingSingleBytes"]) == 14 and
          len(jsonload(REF/"prompt-profile.json")["languages"]) == 102,"Codec and prompt inventory")
    formal = jsonload(REF/"unicode-evidence.json")
    external = [CATALOG,CORPUS,RESEARCH/"transformers-5.6.0-py3-none-any.whl",RESEARCH/"transformers-5.6.0-wheel.json",
                RESEARCH/"modern-runtime/transformers/models/hunyuan_v1_dense/modeling_hunyuan_v1_dense.py",
                RESEARCH/"modern-runtime/tokenizers/tokenizers.pyd"]
    for name,meta in formal.items():
        check(identity(RESEARCH/name) == meta,"Unicode evidence changed")
        external.append(RESEARCH/name)
    for row in src["files"]:
        path = SOURCE/row["file"]
        check(identity(path) == {k:row[k] for k in ("bytes","sha256")}, "Original source drift after staging")
        external.append(path)
    external.extend(NATIVE/n for n in ("model.safetensors","config.json","export-manifest.json"))
    external.extend(p for p in TOOLS.iterdir() if p.suffix in (".py",".md"))
    external.extend(runtime_evidence())
    summary = {**validate_rows(),**validate_numeric(), "codecCases":len(codec["cases"]),
               "decodeCases":len(codec["decodeCases"])}
    data = dict(format="maomi-hunyuan-source-reference-v1",scope="offline original HF, independent of C#",
                summary=summary,payloads=payloads(REF), runs=checked_runs(),
                externalInputsAndTools={str(p):identity(p) for p in sorted(set(external))})
    write_json(REF/"index.json",data)
    print("Verified and sealed",summary,"index SHA256",digest(REF/"index.json"),flush=True)


def verify(expected):
    check(expected == digest(REF/"index.json"), "Reference index digest changed")
    native_inventory()
    data = jsonload(REF/"index.json")
    check(data["payloads"] == payloads(REF),"Frozen payload inventory/digests changed")
    for name,meta in data["externalInputsAndTools"].items():
        check(identity(Path(name)) == meta, f"External input/tool changed: {name}")
    for name,run in data["runs"].items():
        for file,meta in run["files"].items():
            check(identity(OUT/"runs"/name/file) == meta, "Run evidence changed")
    print("Verified frozen index",expected,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="EXPECTED_INDEX_SHA256")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        build()
