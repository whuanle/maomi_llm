"""Independent same-checkpoint JevOS v4 reference. Never imported by Runtime.

Official gguf dequantization + PyTorch F32 operators. GGUF Q/K matrices are in
GGML's adjacent-pair RoPE ordering, not HF's split-half ordering.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_SHA = "7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c"
Q4_SHA = "6303272b640dfd97f37b2a204ead7915cc799b09de18a6a9d1c7659c94ce53a0"
TOKENIZER_SHA = "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"
H, QH, KH, D, FF, LAYERS = 1536, 16, 2, 128, 4608, 17


def prompt(evidence, question):
    return "<s><evidence>\n" + evidence.strip() + "\n</evidence>\n\nQuestion: " + question.strip() + "\nAnswer:"


class Reference:
    def __init__(self, model, threads):
        torch.set_num_threads(threads)
        self.reader = gguf.GGUFReader(str(model))
        self.directory = {t.name: t for t in self.reader.tensors}
        self.weights = {}
        self.frequency = torch.tensor([5000000 ** (-i / 64) for i in range(64)], dtype=torch.float32)

    def weight(self, name):
        if name not in self.weights:
            t = self.directory[name]
            self.weights[name] = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
        return self.weights[name]

    def rows(self, name, indices):
        t = self.directory[name]
        return torch.from_numpy(gguf.quants.dequantize(t.data[indices], t.tensor_type).copy())

    @torch.inference_mode()
    def infer(self, ids, traces=False):
        started = time.perf_counter()
        x = self.rows("token_embd.weight", ids)
        n = len(ids)
        angles = torch.arange(n, dtype=torch.float32)[:, None] * self.frequency[None]
        cos, sin = angles.cos()[None], angles.sin()[None]
        captured = {}

        def trace(prefix):
            if traces:
                captured[prefix + "-first"] = x[0].tolist()
                captured[prefix + "-last"] = x[-1].tolist()

        def norm(a, w):
            return (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)) * w

        def rope(y, heads):
            y = y.reshape(n, heads, D).transpose(0, 1)
            a, b = y[..., 0::2], y[..., 1::2]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

        trace("embedding")
        for layer in range(LAYERS):
            p = f"blk.{layer}."
            normalized = norm(x, self.weight(p + "attn_norm.weight"))
            q = rope(torch.nn.functional.linear(normalized, self.weight(p + "attn_q.weight")), QH)
            k = rope(torch.nn.functional.linear(normalized, self.weight(p + "attn_k.weight")), KH)
            v = torch.nn.functional.linear(normalized, self.weight(p + "attn_v.weight")).reshape(n, KH, D).transpose(0, 1)
            # Independent F32 causal scaled dot-product attention with explicit GQA repeat.
            kk = k.repeat_interleave(QH // KH, 0)
            vv = v.repeat_interleave(QH // KH, 0)
            scores = (q @ kk.transpose(-1, -2)) / math.sqrt(D)
            mask = torch.ones(n, n, dtype=torch.bool).triu(1)
            attended = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ vv).transpose(0, 1).reshape(n, QH * D)
            x = x + torch.nn.functional.linear(attended, self.weight(p + "attn_output.weight"))
            normalized = norm(x, self.weight(p + "ffn_norm.weight"))
            gate = torch.nn.functional.linear(normalized, self.weight(p + "ffn_gate.weight"))
            up = torch.nn.functional.linear(normalized, self.weight(p + "ffn_up.weight"))
            x = x + torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, self.weight(p + "ffn_down.weight"))
            if layer == 0:
                trace("block0")
        last = norm(x[-1], self.weight("output_norm.weight"))
        if traces:
            captured["final-norm-last"] = last.tolist()
        logits = torch.nn.functional.linear(last, self.rows("output.weight", [37, 38])).tolist()
        probability = float(torch.tensor(logits, dtype=torch.float64).softmax(0)[1])
        return {"logits": logits, "yesProbability": probability, "traces": captured,
                "referenceMs": (time.perf_counter() - started) * 1000}


def expand(row):
    q = row["request"]["questions"]["route"]
    instructions = q["instructions"]
    kind = q["type"]
    if kind == "noul":
        # Native API describes yes/no answers; server.cpp builds the final boolean prompt.
        criteria = q.get("criteria", {})
        return [(instructions, {"yes": criteria.get("true"), "no": criteria.get("false")})]
    if kind == "choice":
        options = [k + ": " + value for k, value in q["criteria"].items()]
        base = instructions + "\nCandidates:" + "".join("\n- " + value for value in options)
        return [(base + "\nAmong the candidates, is it this one?\nCandidate: " + option, {}) for option in options]
    levels = q["criteria"]
    base = instructions + "\nScale from lowest to highest: " + " < ".join(levels)
    return [(base + "\nIs the answer at the following level or higher?\nLevel: " + level, {}) for level in levels[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", type=Path, default=Path("G:/models/maomi-bench/jevos-v4"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--corpus", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.threads <= 16 or args.limit < 0:
        ap.error("threads must be 1..16 and limit nonnegative")
    if args.output is None:
        args.output = ROOT / "artifacts/jevos-reference" / ("reference-q4.json" if args.q4 else "reference.json")
    model = args.model_root / ("jevos-v4-q4_k_m.gguf" if args.q4 else "jevos-v4-q8_0.gguf")
    with model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != (Q4_SHA if args.q4 else MODEL_SHA):
        raise ValueError("Frozen GGUF hash mismatch")
    tokenizer_file = args.model_root / "model/tokenizer.json"
    if hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Frozen tokenizer hash mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    ref = Reference(model, args.threads)
    cases = [{"id": "greeting", "prompt": prompt("Hello.", "Is this a greeting?")},
             {"id": "negative", "prompt": prompt("The sky is blue.", "Is the sky green?")},
             {"id": "chinese", "prompt": prompt("我想申请退款。", "Is the customer asking for a refund?")},
             {"id": "single-bos", "prompt": "<s>"},
             {"id": "literal-special", "prompt": prompt("<think>test</think> 123456789", "Does the evidence contain digits?")}]
    if args.corpus:
        corpus = ROOT / "artifacts/community-reference/data/decision.jsonl"
        for line in corpus.read_text("utf-8").splitlines():
            row = json.loads(line)
            for i, (question, _) in enumerate(expand(row)):
                cases.append({"id": row["id"] + f"-{i}", "prompt": prompt(row["request"]["state"], question), "sourceId": row["id"]})
    if args.limit:
        cases = cases[:args.limit]
    report = {"modelSha256": digest, "tokenizerSha256": TOKENIZER_SHA, "gguf": "0.19.0", "torch": torch.__version__, "threads": args.threads,
              "arithmetic": "F32 weights dequantized by official gguf; Torch F32 CPU projections/RMS/GQA/adjacent-pair RoPE; no Core/runtime code",
              "gates": {"embeddingAbs": 1e-6, "hiddenAbs": .003, "hiddenCosine": .99999, "logitAbs": .01, "probabilityAbs": .002}, "cases": []}
    for index, case in enumerate(cases):
        ids = tokenizer.encode(case["prompt"], add_special_tokens=False).ids
        if not 1 <= len(ids) <= 512 or len(case["prompt"].encode()) > 32768:
            raise ValueError(f"Frozen corpus exceeds support limit: {case['id']}")
        result = ref.infer(ids, traces=index < 5)
        report["cases"].append({**case, "tokens": ids, **result})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
        print(case["id"], len(ids), result["logits"], result["yesProbability"], f"{result['referenceMs']:.1f}ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
