"""Compare fixed-prefix logits on pinned CTranslate2 and both C# source trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from corpus import QINGYI, ROOT, digest


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")


def native(args, tree, label):
    src = tree / "src/Maomi.LLM.Runtime.Translation.QingYi"
    source = {file.name: digest(file) for file in sorted(src.glob("*.cs"))}
    if (src / "Linear.Workers.cs").exists():
        source["../ModelKernels/ParallelProjection.cs"] = digest(src.parent / "ModelKernels/ParallelProjection.cs")
    build = args.work / label / "build"
    subprocess.run(["dotnet", "build", str(HERE / "Probe.csproj"), "-c", "Release", "-v:q",
                    "-p:NuGetAudit=false", f"-p:Tree={tree}", "--artifacts-path", str(build)], check=True)
    exe = build / "bin/Probe/release/Probe.dll"
    subprocess.run(["dotnet", str(exe), str(args.model), str(HERE / "requests.jsonl"),
                    str(args.work / label), "61440"], check=True)
    output = json.loads((args.work / label / "probe.json").read_bytes())
    if any(digest(src / name) != sha for name, sha in source.items()):
        raise ValueError("Source modified during build")
    write(HERE / (label + ".json"), dict(source=source, dll=digest(exe), rows=output))
    return output


def upstream(args):
    import ctranslate2 as ct
    import numpy as np
    import sentencepiece as sp

    tokenizer = sp.SentencePieceProcessor(model_file=str(args.model / "spm.model"))
    engine = ct.Translator(str(args.model), device="cpu", compute_type="int8", inter_threads=1, intra_threads=1)
    requests = []
    folder = args.work / "ct2"
    folder.mkdir(exist_ok=True, parents=True)
    for pair in ["en-zh", "zh-en"]:
        data = [json.loads(s) for s in (ROOT / f"data/tune.{pair}.jsonl").read_text(encoding="utf8").splitlines()]
        for band in ["q1", "q2", "q3", "q4", "q5"]:
            row = next(r for r in data if r["group"] == band)
            source = [f"<2{row['target']}>", *tokenizer.encode(row["text"], out_type=str)]
            key = f"tune.{pair}.{band}"
            options = dict(beam_size=1, min_decoding_length=0, max_decoding_length=8,
                           max_input_length=0, return_end_token=True, return_logits_vocab=True)
            free = engine.translate_batch([source], **options)[0]
            prefix = free.hypotheses[0][:-1]
            forced = engine.translate_batch([source], target_prefix=[prefix], **options)[0]
            values = np.asarray(forced.logits, dtype="<f4")[0]
            if (values.shape != (len(prefix)+1, 48000) or not np.isfinite(values).all()
                    or not np.array_equal(values, np.asarray(free.logits, dtype="<f4")[0])):
                raise ValueError(f"Free and forced CT2 logits differ on {key}")
            # A positive maximum rules out log probabilities.
            if not np.all(values.max(axis=1) > 0):
                raise ValueError(f"Unexpected normalization on {key}")
            values.tofile(folder / (key + ".f32"))
            requests.append(dict(key=key, id=row["id"], text=row["text"], target=row["target"],
                                 sourceIds=[tokenizer.piece_to_id(v) for v in source] + [3],
                                 prefix=[tokenizer.piece_to_id(v) for v in prefix]))
    (HERE / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests),
                                         encoding="utf8", newline="\n")
    return dict(ct2=ct.__version__, computeType=engine.compute_type, options=options,
                modelSha256=digest(args.model / "model.bin"), spmSha256=digest(args.model / "spm.model"))


def compare(args, info, base, opt):
    import numpy as np

    per_step = []
    csharp = []
    for before, after in zip(base, opt, strict=True):
        key = before["key"]

        def logits(label):
            return np.fromfile(args.work / label / (key + ".f32"), dtype="<f4").reshape(-1, 48000)
        native_a, native_b, reference = logits("base"), logits(args.label), logits("ct2")
        if native_a.shape != native_b.shape or native_a.shape != reference.shape:
            raise ValueError("Unexpected output shape")
        diffs = [k for k in ["key", "ids", "prefix", "encoderHash", "crossHashes", "cacheHashes"]
                 if before[k] != after[k]]
        hashes = {label: hashlib.sha256(value.tobytes()).hexdigest()
                  for label, value in [("base", native_a), ("opt", native_b), ("ct2", reference)]}
        csharp.append(dict(key=key, changed=diffs, sha256=hashes,
                           maxAbs=float(np.max(np.abs(native_a-native_b)))))
        for i, (actual, oracle) in enumerate(zip(native_b, reference, strict=True)):
            diff = np.abs(actual.astype(np.float64)-oracle)
            top1 = int(actual.argmax())
            top2 = int(oracle.argmax())
            per_step.append(dict(key=key, step=i, maxAbs=float(diff.max()), meanAbs=float(diff.mean()),
                                 rmse=float(np.sqrt(np.mean(diff*diff))), nativeTop1=top1, ct2Top1=top2,
                                 nativeScores=[float(actual[top1]), float(actual[top2])],
                                 ct2Scores=[float(oracle[top1]), float(oracle[top2])]))
    stats = dict(steps=len(per_step), identicalNative=sum(not item["changed"] and
                 item["sha256"]["base"] == item["sha256"]["opt"] for item in csharp),
                 nativeVsCt2Top1=sum(row["nativeTop1"] == row["ct2Top1"] for row in per_step),
                 nativeVsCt2MaxAbs=max(row["maxAbs"] for row in per_step),
                 nativeVsCt2MeanAbs=sum(row["meanAbs"] for row in per_step)/len(per_step))
    name = "comparison.json" if args.label == "opt" else f"comparison.{args.label}.json"
    write(HERE / name, dict(**info, **stats, label=args.label, native=csharp, stepsBySample=per_step))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("G:/maomi-translation-base"))
    parser.add_argument("--opt", type=Path, default=ROOT.parents[2])
    parser.add_argument("--model", type=Path, default=QINGYI)
    parser.add_argument("--work", type=Path, default=Path("G:/mt-lab/ref/prefix"))
    parser.add_argument("--label", default="opt")
    args = parser.parse_args()
    psutil.Process().cpu_affinity([12, 13, 14, 15])
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", DOTNET_TieredCompilation="0",
                      DOTNET_PROCESSOR_COUNT="4")
    info = upstream(args)
    baseline = native(args, args.base, "base")
    candidate = native(args, args.opt, args.label)
    compare(args, info, baseline, candidate)
