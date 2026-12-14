"""Keep original BF16 storage and bind executable tokenizer/prompt and bounded RoPE constants."""
from common import (ASSISTANT, BOS, CAT_SHA, EOS, LIMIT, NATIVE, OUT, RESEARCH, REF, SOURCE, TEMPLATE,
                    USER, check, digest, encoded, identity, jsonload, language_map, load, lock,
                    runtime, snapshot, write_json)
from pathlib import Path
import hashlib
import json
import math
import os
import struct
import tempfile

from safetensors import safe_open
import torch


def raw(t):
    return memoryview(t.detach().contiguous().view(torch.uint8).numpy()).cast("B")


def aux_data(staged, tok, model):
    backend = json.loads(tok.backend_tokenizer.to_str())
    vocab = backend["model"]["vocab"]
    pairs = backend["model"]["merges"]
    added = backend["added_tokens"]
    check(len(vocab) == 120000 and set(vocab.values()) == set(range(120000)), "BPE vocabulary")
    check(len(pairs) == len({tuple(p) for p in pairs}) == 119758 and
          all(len(p) == 2 and p[0] in vocab and p[1] in vocab and "".join(p) in vocab for p in pairs), "BPE merges")
    check(len(added) == 818 and sum(a["special"] for a in added) == 803 and
          {a["id"] for a in added} == set(range(120000,120818)) and
          all(not any(a[f] for f in ("single_word","normalized","lstrip","rstrip")) for a in added), "Added tokens")
    names = language_map(staged)
    spec = dict(version=1, promptVersion="model-card-english-default-v1", instruction=TEMPLATE,
                bos=BOS, userMarker=USER, assistantMarker=ASSISTANT, defaultSource="en", defaultTarget="zh",
                sourceLanguageMentionedInPrompt=False, messages=[{"role":"user","content":"formatted instruction"}],
                languages=names, addGenerationPrompt=True, addSpecialTokensAfterRendering=False,
                skipSpecialTokensOnDecode=True, cleanUpTokenizationSpaces=False,
                outputTrim=False, sourceGeneration=jsonload(staged / "generation_config.json"),
                generation={"do_sample": False, "num_beams": 1, "repetition_penalty": 1.05,
                            "forced_eos_token_id": EOS, "max_new_tokens": LIMIT},
                bounds={"rawSourceUtf8Bytes":65536,"normalizedSourceUtf8Bytes":262144,"promptTokens":512,
                        "minNewTokens":1,"maxNewTokens":160,"positionRows":672,"maxForwardedTokens":671},
                specialIds={"bos":tok.bos_token_id,"eos":tok.eos_token_id,"pad":tok.pad_token_id,
                            "user":tok.convert_tokens_to_ids(USER),"assistant":tok.convert_tokens_to_ids(ASSISTANT)})
    check(spec["specialIds"] == {"bos":120000,"eos":120020,"pad":120002,"user":120006,"assistant":120007},
          "Special token mapping")
    categories = RESEARCH / "unicode-category-probe-v1/categories.json"
    check(digest(categories) == "90f91034a867ee40a6bb1fb8ea557b64b578a731591fc4a31264147f8de4f4e1", "Unicode categories")
    rb = model.model.rotary_emb
    base = 10000.0 * 1000.0 ** (128 / 126)
    inv = 1.0 / (base ** (torch.arange(0, 128, 2).float() / 128))
    check(torch.equal(inv, rb.inv_freq) and torch.equal(inv, rb.original_inv_freq), "Resolved NTK alpha frequencies")
    cos, sin = rb(torch.empty(1, dtype=torch.float32), torch.arange(672).unsqueeze(0))
    check(cos.shape == sin.shape == (1,672,128) and torch.equal(inv,rb.inv_freq), "Bounded RoPE table")
    data = {}
    for name, tensor in (("maomi.rope.cos", cos[0]), ("maomi.rope.sin", sin[0]), ("maomi.rope.inv_freq", rb.inv_freq)):
        check(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), "Nonfinite RoPE data")
        data[name] = ("F32",list(tensor.shape), bytes(raw(tensor)))
    for name, blob in (("maomi.tokenizer.backend_json", encoded(backend)),
                       ("maomi.prompt_profile_json", encoded(spec)),
                       ("maomi.tokenizer.unicode_categories_json",categories.read_bytes())):
        data[name] = ("I8", [len(blob)], blob)
    return data, spec


def read_header(stream):
    size, = struct.unpack("<Q", stream.read(8))
    check(0 < size <= 2**24, "Invalid safetensors header size")
    header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def shape_contract():
    shapes = {"model.embed_tokens.weight":[120818,2048], "model.norm.weight":[2048]}
    per_layer = {"input_layernorm":[2048], "post_attention_layernorm":[2048], "mlp.gate_proj":[6144,2048],
                 "mlp.up_proj":[6144,2048], "mlp.down_proj":[2048,6144], "self_attn.q_proj":[2048,2048],
                 "self_attn.o_proj":[2048,2048], "self_attn.k_proj":[512,2048],"self_attn.v_proj":[512,2048],
                 "self_attn.query_layernorm":[128],"self_attn.key_layernorm":[128]}
    for i in range(32):
        shapes.update({f"model.layers.{i}.{key}.weight": shape for key,shape in per_layer.items()})
    return shapes


def build_tensor_file(source, path, aux, profile, model):
    params = dict(model.named_parameters())
    shapes = shape_contract()
    records = {}
    with source.open("rb") as original:
        neural, data_start = read_header(original)
        check(neural.keys() == params.keys() == shapes.keys() and len(neural) == 354, "Neural parameter inventory")
        entries = {}
        for name, entry in neural.items():
            start,end = entry["data_offsets"]
            shape = entry["shape"]
            check(entry["dtype"] == "BF16" and list(params[name].shape) == shape == shapes[name] and
                  end-start == 2*math.prod(shape), f"Source tensor {name}")
            entries[name] = ("BF16",shape,end-start)
        entries.update({name:(dtype,shape,len(blob)) for name,(dtype,shape,blob) in aux.items()})
        order = sorted(entries, key=lambda name: ({"F32":0,"BF16":1,"I8":2}[entries[name][0]], name))
        header = {"__metadata__":{"format":"pt","maomi_hunyuan_profile":json.dumps(profile, separators=(",",":"),sort_keys=True)}}
        offset = 0
        for name in order:
            dtype,shape,length = entries[name]
            header[name] = dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+length])
            offset += length
        header_bytes = json.dumps(header,separators=(",",":")).encode("ascii")
        header_bytes += b" " * (-len(header_bytes) % 8)
        with path.open("xb") as output:
            output.write(struct.pack("<Q",len(header_bytes)))
            output.write(header_bytes)
            for name in order:
                dtype,shape,length = entries[name]
                sha = hashlib.sha256()
                if name in neural:
                    original.seek(data_start + neural[name]["data_offsets"][0])
                    remaining = length
                    while remaining:
                        block = original.read(min(remaining,8 << 20))
                        check(bool(block), "Truncated source")
                        output.write(block)
                        sha.update(block)
                        remaining -= len(block)
                else:
                    block = aux[name][2]
                    output.write(block)
                    sha.update(block)
                records[name] = dict(dtype=dtype,shape=shape,bytes=length,sha256=sha.hexdigest())
                if name in neural:
                    records[name]["sourceSha256"] = sha.hexdigest()
            output.flush()
            os.fsync(output.fileno())
    # Validate using a separate reader. Check the actual F32 oracle values against the original
    # BF16 values in bounded slices, and hash every exported payload independently.
    with safe_open(str(path), framework="pt", device="cpu") as exported:
        check(set(exported.keys()) == records.keys(), "Exported inventory differs")
        check(json.loads(exported.metadata()["maomi_hunyuan_profile"]) == profile, "Container metadata mismatch")
        for name, record in records.items():
            tensor = exported.get_tensor(name)
            expected_dtype = {"F32":torch.float32,"I8":torch.int8,"BF16":torch.bfloat16}[record["dtype"]]
            check(tensor.dtype == expected_dtype and list(tensor.shape) == record["shape"] and
                  hashlib.sha256(raw(tensor)).hexdigest() == record["sha256"], f"Export verification: {name}")
            if name in neural:
                matrix = tensor.view(-1)
                original_values = params[name].view(-1)
                for begin in range(0,matrix.numel(),1 << 20):
                    chunk = slice(begin,begin+(1 << 20))
                    expanded = matrix[chunk].float()
                    check(bool(torch.isfinite(expanded).all()) and torch.equal(expanded, original_values[chunk]),
                          f"Nonfinite or unequal oracle values: {name}")
                del expanded
                del matrix, original_values
            del tensor
    return records


def publish_bundle(staged, target):
    # On Windows DELETE_ON_CLOSE releases the writer lock even when its process dies.
    # The manifest is the completion marker. A replay can finish an interrupted publication.
    names = ("model.safetensors","config.json","export-manifest.json")
    lock_path = target / ".publishing"
    delete_on_close = getattr(os,"O_TEMPORARY",0)
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | delete_on_close)
    installed = []
    try:
        for name in names:
            final = target/name
            if final.exists():
                check(identity(staged/name) == identity(final), f"Refusing conflicting native export {name}")
        for name in names:
            final = target/name
            if not final.exists():
                os.link(staged/name,final)
                installed.append(final)
    except BaseException:
        for path in reversed(installed):
            path.unlink()
        raise
    finally:
        os.close(fd)
        if not delete_on_close:
            lock_path.unlink()


def export(staged, src):
    tok, model, diagnostics = load(staged)
    aux, spec = aux_data(staged,tok,model)
    native_profile = {"version":1,"id":src["id"],"source_repo":src["repo"],"source_revision":src["revision"],
                      "source_sha256":digest(staged / src["weightFile"]),"weights":"BF16","activations":"F32","kv":"F32"}
    cfg = jsonload(staged / "config.json")
    cfg["maomi_hunyuan_profile"] = native_profile
    NATIVE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-",dir=NATIVE) as tmp:
        tmp = Path(tmp)
        target = tmp / "model.safetensors"
        records = build_tensor_file(staged / src["weightFile"], target, aux, native_profile, model)
        shared = "model.embed_tokens.weight"
        numel = sum(math.prod(r["shape"]) for r in records.values() if r["dtype"] == "BF16")
        check(numel == src["parameters"] == 1791080448, "Unique neural parameter count")
        write_json(tmp / "config.json",cfg)
        manifest = dict(profile=native_profile,sourceFiles=src["files"],catalogSha256=CAT_SHA,model=identity(target),
                        config=identity(tmp/"config.json"),tensors=records,neuralTensorCount=354,
                        uniqueNeuralElements=numel, auxiliaryTensorCount=len(aux), sourceUnusedKeys=[],
                        sourceDtype="BF16", verifiedAllBF16ValuesAgainstF32Oracle=True, loadingDiagnostics=diagnostics,
                        aliases={"lm_head.weight":{"stored":False,"tiedByObjectIdentityTo":shared,
                                "sourceEmbeddingSha256":records[shared]["sha256"]}},
                        ropeParameters=model.config.rope_parameters,resolvedBase=10000.0*1000.0**(128/126),
                        layout="Original HF row-major dimensions. F32, BF16, I8 groups stored in name order.")
        write_json(tmp / "export-manifest.json",manifest)
        publish_bundle(tmp,NATIVE)
        write_json(REF / "export-manifest.json",manifest)
        write_json(REF / "prompt-profile.json",spec)
        print("verified",len(records),numel,manifest["model"],flush=True)


def main():
    runtime()
    src = lock()
    with snapshot(SOURCE,src["files"],OUT) as staged, torch.inference_mode():
        export(staged, src)


if __name__ == "__main__":
    main()
