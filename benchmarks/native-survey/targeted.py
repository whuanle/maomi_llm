"""Offline CPU comparison. Feed the JSONL from targeted.cs, one process per CPU mask."""
import ctypes
import json
import os
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
cases = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8-sig").splitlines()]
threads = cases[0]["permits"]
if any(x["permits"] != threads for x in cases):
    raise ValueError("Mixed thread budgets")
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.GetCurrentProcess.restype = ctypes.c_void_p
proc = ctypes.c_void_p(kernel.GetCurrentProcess())
if not kernel.SetProcessAffinityMask(proc, ctypes.c_size_t({1: 256, 4: 1360}[threads])):
    raise ctypes.WinError(ctypes.get_last_error())


def cycles():
    n = ctypes.c_ulonglong()
    if not kernel.QueryProcessCycleTime(proc, ctypes.byref(n)):
        raise ctypes.WinError(ctypes.get_last_error())
    return n.value


import torch
import transformers as hf
from safetensors.torch import load_file

torch.set_num_threads(threads)
torch.set_num_interop_threads(1)
print(torch.__version__, hf.__version__, file=sys.stderr)


def create(name):
    folder = root / name
    if name.startswith("m2m100"):
        tokenizer = hf.M2M100Tokenizer.from_pretrained(folder, src_lang="en", tgt_lang="zh", local_files_only=True)
        model = hf.M2M100ForConditionalGeneration(hf.M2M100Config.from_pretrained(folder, local_files_only=True))
        state = {k: v for k, v in load_file(folder / "maomi-m2m100-f32/model.safetensors").items()
                 if k.startswith("model.")}
        for key in ("model.decoder.embed_tokens.weight", "model.encoder.embed_tokens.weight", "lm_head.weight"):
            state[key] = state["model.shared.weight"]
        model.load_state_dict(state, strict=True)
        model.eval()

        def translate(text):
            x = tokenizer(text, return_tensors="pt")
            y = model.generate(**x, forced_bos_token_id=tokenizer.get_lang_id("zh"),
                               num_beams=1, do_sample=False, use_cache=True,
                               max_new_tokens=160, early_stopping=False)[0]
            ids = y.tolist()
            return dict(ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True),
                        count=x.input_ids.shape[1])

        return tokenizer, translate

    tokenizer = hf.AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
    model = hf.BertModel(hf.BertConfig.from_pretrained(folder, local_files_only=True), add_pooling_layer=False)
    state = {k: v for k, v in load_file(folder / "model.safetensors").items()
             if not k.startswith("pooler.") and k != "embeddings.position_ids"}
    model.load_state_dict(state, strict=True)
    model.eval()

    def embed(text):
        hidden = model(**tokenizer(text, return_tensors="pt")).last_hidden_state
        pooled = hidden[:, 0] if name.startswith("bge-") else hidden.mean(dim=1)
        return torch.nn.functional.normalize(pooled, dim=1)[0].tolist()

    return tokenizer, embed


@torch.inference_mode()
def compare():
    previous = None
    for case in cases:
        name, text = case["name"], case["input"]
        if name != previous:
            tokenizer, run = create(name)
            previous = name
        tokens = tokenizer(text).input_ids
        if case["ids"] and tokens != case["ids"]:
            raise ValueError((name, tokens, case["ids"]))
        expected = run(text)
        if case["ids"]:
            a, b = (torch.tensor(v, dtype=torch.float64) for v in (expected, case["result"]))
            cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
            error = (a - b).abs().max().item()
            if not (cosine >= 0.99999 and error <= 1e-4):
                raise ValueError((name, cosine, error))
            case.update(cosine=cosine, max_abs=error)
        elif expected != case["result"]:
            raise ValueError((name, expected, case["result"]))
        ms, costs = [], []
        for i in range(-2, len(case["samples"])):
            initial = cycles()
            start = time.perf_counter_ns()
            result = run(text)
            elapsed = time.perf_counter_ns() - start
            cost = cycles() - initial
            if result != expected:
                raise ValueError("Unstable result " + name)
            if i >= 0:
                ms.append(elapsed / 1e6)
                costs.append(cost)
        case.update(ids=tokens, samples=ms, cycles=costs, result=expected)
        print(json.dumps(case), flush=True)


compare()
