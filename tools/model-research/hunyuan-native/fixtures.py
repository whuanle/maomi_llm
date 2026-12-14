"""Freeze complete small intermediate tensors, immutable tokenizer evidence and byte-level edge cases."""
from common import (ASSISTANT, EOS, OUT, RESEARCH, REF, SOURCE, TOL, check, decode, digest, identity,
                    jsonload, language_map, load, lock, prompt, runtime, snapshot, write_json, write_payload)
from contextlib import ExitStack
import json
from pathlib import Path
import torch
from predictions import choose


def save_numeric(name, tensor):
    check(tensor.dtype == torch.float32 and tensor.device.type == "cpu" and bool(torch.isfinite(tensor).all()),
          f"Non-F32/nonfinite checkpoint {name}")
    path = REF / "numeric" / (name + ".f32")
    array = tensor.detach().contiguous().numpy().astype("<f4",copy=False)
    write_payload(path, lambda f: f.write(memoryview(array).cast("B")))
    return dict(file=path.name,shape=list(array.shape),dtype="F32_LE",**identity(path))


def captured_step(model, inputs, cache, stage, records):
    # Actual HF module outputs and inputs, before the cache is mutated by the next decode.
    def capture(label,tensor):
        records[stage+"."+label] = save_numeric(stage+"."+label, tensor)
    def record(module,label,transform):
        def hook(_,args,out):
            capture(label, transform(out))
        scope.callback(module.register_forward_hook(hook).remove)
    def before(module,label,transform):
        def hook(_,args):
            capture(label,transform(args[0]))
        scope.callback(module.register_forward_pre_hook(hook).remove)
    def row(t): return t[0]
    def projected(t): return t[0].reshape(t.shape[1],-1,128)
    def heads(t): return t[0].transpose(0,1)
    with ExitStack() as scope:
        record(model.model.embed_tokens,"embeddings",row)
        record(model.model.norm,"final_norm",row)
        for i in (0,31):
            layer = model.model.layers[i]
            name = f"layer{i}."
            record(layer,name+"output",row)
            for key,proj,norm in (("q",layer.self_attn.q_proj,layer.self_attn.query_layernorm),
                                  ("k",layer.self_attn.k_proj,layer.self_attn.key_layernorm)):
                record(proj,name+key+"_before_rope",projected)
                before(norm,name+key+"_after_rope",heads)
                record(norm,name+key+"_after_norm",heads)
        result = model(input_ids=torch.tensor([inputs]),past_key_values=cache,use_cache=True,logits_to_keep=1)
    cache = result.past_key_values
    for i in (0,31):
        for label,tensor in (("k",cache.layers[i].keys),("v",cache.layers[i].values)):
            capture(f"layer{i}.cache_{label}",heads(tensor))
    logits = result.logits[0,-1]
    capture("last_logits",logits)
    return logits,cache


def numerical(model,tok,names):
    row = prompt(tok,names,"Hello, world!","en","zh")
    ids = row["promptIds"]
    records = {}
    logits,cache = captured_step(model,ids,None,"prefill",records)
    first = choose(logits,ids)
    check(first != EOS and int(cache.get_seq_length()) == len(ids), "Unexpected first step")
    cached,cache = captured_step(model,[first],cache,"decode1",records)
    check(int(cache.get_seq_length()) == len(ids)+1,"Cached step length")
    full = model(input_ids=torch.tensor([ids+[first]]),use_cache=False,logits_to_keep=1)
    full_logits = full.logits[0,-1]
    records["decode1.full_prefix_last_logits"] = save_numeric("decode1.full_prefix_last_logits",full_logits)
    diff = float((cached-full_logits).abs().max())
    check(diff <= TOL and int(cached.argmax()) == int(full_logits.argmax()) and
          choose(cached,ids+[first]) == choose(full_logits,ids+[first]), "Full-prefix/cached mismatch")
    write_json(REF / "numeric.json", dict(**row,firstToken=first,secondToken=choose(cached,ids+[first]),
               maxAbsGate=TOL,fullPrefixMaxAbs=diff,rawArgmax=int(cached.argmax()),
               firstCacheLength=len(ids),secondCacheLength=int(cache.get_seq_length()),
               headLayout="All Q/K and KV tensors [token, head, 128]. Hidden states [token, 2048].",
               checkpoints=records))


def added_segments(tok, text, encoded):
    """Use upstream token boundaries to separate added literals from normal bytes before pretokenization."""
    pre = tok.backend_tokenizer.pre_tokenizer
    segments = []
    start = 0
    def ordinary(a,b):
        if a != b:
            segments.append(dict(kind="ordinary",text=text[a:b],offsets=[a,b],
                                 pretokenized=pre.pre_tokenize_str(text[a:b])))
    for token_id,(a,b) in zip(encoded.ids,encoded.offsets):
        if token_id >= 120000:
            ordinary(start,a)
            segments.append(dict(kind="added",id=token_id,text=text[a:b],offsets=[a,b]))
            start = b
    ordinary(start,len(text))
    return segments


def codec(tok,names,staged,env):
    backend = tok.backend_tokenizer
    obj = json.loads(backend.to_str())
    added = obj["added_tokens"]
    non_special = [a for a in added if not a["special"]]
    check(len(non_special) == 15,"Nonspecial added flags")
    examples = ["", "Hello, world!", "  \t\r\n", "a\u0000b", "e\u0301\u0327Ａé",
                "A𐐀𞤀𝟘👩🏽‍💻🦙𠀀B", "\n \u00a0\u2003\u2028\t  word  \r\n", "\r", "A\r\nB\rC",
                "東京カタカナひらがな㐀中文かな!",
                "0 1234567890 １２３４ 𐒠𐒡²Ⅵ", "a!—?…\n!can't I'LL we're she’d A1_2",
                "abc\ufffd\u0080\u07ff\U0010ffff", "a"+ASSISTANT+"b<｜hy_Assistant｜",
                "".join(a["content"] for a in non_special), "X"+added[0]["content"]+non_special[0]["content"]+"Y",
                " 🦙\u200d\u2764\ufe0f\u200d🙂 e\u0301\x00", "你好，世界！"]
    cases = []
    for text in examples:
        enc = backend.encode(text,add_special_tokens=False)
        row = prompt(tok,names,text,"en","zh")
        check(enc.ids == row["sourceIds"],"Raw codec drift")
        cases.append(dict(**row,normalized=backend.normalizer.normalize_str(text),
                          rawPretokenized=backend.pre_tokenizer.pre_tokenize_str(text),segments=added_segments(tok,text,enc),
                          tokens=enc.tokens,offsets=enc.offsets,decoded=decode(tok,enc.ids)))
    emoji = tok("🦙",add_special_tokens=False)["input_ids"]
    samples = [[],emoji,emoji[:1],emoji[:-1],emoji[-1:],emoji[::-1],[emoji[0],EOS,*emoji[1:]],
               [emoji[0],non_special[0]["id"],*emoji[1:]], [0,EOS,1], [EOS,EOS], [0,0,1]]
    samples += [[a["id"]] for a in added]
    # Locate corpus-specific ByteLevel symbols. Fourteen byte values have no one-byte vocab ID.
    visible = list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping = {n:chr(n) for n in visible}
    for i,n in enumerate(n for n in range(256) if n not in mapping):
        mapping[n] = chr(256+i)
    byte_ids = [obj["model"]["vocab"].get(mapping[i]) for i in range(256)]
    missing = [i for i,token_id in enumerate(byte_ids) if token_id is None]
    check(missing == [13,192,193,*range(245,256)] and obj["model"]["byte_fallback"] is False and
          obj["model"]["unk_token"] is None and tok("\r",add_special_tokens=False)["input_ids"] == [],
          "Source byte coverage")
    samples += [[i] for i in byte_ids if i is not None]
    samples += [[byte_ids[i] for i in seq] for seq in ([0xc3,0xa9],[0xe2,0x82],[0xe2,0x82,0xac],
           [0xe0,0x80,0x80],[0xed,0xa0,0x80],[0xf0,0x90,0x80],[0xf4,0x90,0x80,0x80],[0x80,0,0x80])]
    decode_cases = [dict(ids=ids,skipSpecial=decode(tok,ids),
                    keepSpecial=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)) for ids in samples]
    for a in non_special:
        check(decode(tok,[a["id"]]) == a["content"], "Nonspecial literal unexpectedly stripped")
    check(all(decode(tok,[a["id"]]) == "" for a in added if a["special"]), "Special literal leaked")
    # Inventory pair ranks and actual shared outputs. This snapshot has zero shared targets.
    targets = {}
    collisions = []
    for rank,pair in enumerate(obj["model"]["merges"]):
        target = obj["model"]["vocab"]["".join(pair)]
        if target in targets:
            collisions.append({"outputId":target,"earlier":targets[target],"later":[rank,pair]})
        else:
            targets[target] = [rank,pair]
    check(len(collisions) == 0 and len(targets) == 119758, "Unexpected shared merge outputs")
    write_json(REF/"tokenizer-golden.json", dict(cases=cases,decodeCases=decode_cases,singleByteIds=byte_ids,
               decoder=obj["decoder"],preTokenizer=obj["pre_tokenizer"],normalizer=obj["normalizer"],
               addedTokens=added,mergePairCount=len(obj["model"]["merges"]),sharedOutputPairCount=len(collisions),
               sharedOutputExamples=collisions[:32],missingSingleBytes=missing,backendClass=type(tok).__name__,
               sourceTokenizerJson=identity(staged/"tokenizer.json"),sourceTokenizerConfig=identity(staged/"tokenizer_config.json"),
               offsets="Unicode scalar indices. Ordinary segment pretokenized offsets are relative to that segment."))
    cat = RESEARCH / "unicode-category-probe-v1/categories.json"
    check(digest(cat) == "90f91034a867ee40a6bb1fb8ea557b64b578a731591fc4a31264147f8de4f4e1" and
          jsonload(cat)["nativeModuleSha256"] == env["tokenizers_extension"]["sha256"],"Frozen Unicode category build")
    evidence = [cat, cat.parent/"identity.json", RESEARCH/"probe-unicode-categories.py",
                RESEARCH/"unicode-dotnet-probe-result.json", RESEARCH/"unicode-dotnet-probe/Program.cs"]
    write_json(REF/"unicode-evidence.json",{str(p.relative_to(RESEARCH).as_posix()):identity(p) for p in evidence})


def main():
    env = runtime()
    src = lock()
    with snapshot(SOURCE,src["files"],OUT) as staged, torch.inference_mode():
        tok,model,_ = load(staged)
        names = language_map(staged)
        numerical(model,tok,names)
        codec(tok,names,staged,env)
        print("Verified tokenizer and numeric fixtures",flush=True)


if __name__ == "__main__":
    main()
