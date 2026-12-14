"""Source-only CPU oracle, numerical states, bounded policy and text byte export."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
from common import *
import math
import subprocess
import torch
import sacrebleu
import codec
from schema import expected_schema,validate_header

def generation(limit):
    require(type(limit) is int and 1 <= limit <= 160,"Generated bound1..160")
    return dict(do_sample=False,num_beams=1,repetition_penalty=1.0,max_new_tokens=limit,
                forced_eos_token_id=248044,eos_token_id=[248044,248046],pad_token_id=248044,use_cache=True)

def profile(stage,tok,model,client):
    # Transformers5.6 stores unspecified fields as None and resolves global
    # defaults at generate preparation. Inspect that actual resolver explicitly.
    config,unused = model._prepare_generation_config(None)
    require(not unused,"Unexpected generation preparation kwargs")
    require(config.eos_token_id == [248044,248046] and config.pad_token_id == 248044 and config.bos_token_id is None,"Source generation IDs")
    require(not config.do_sample and config.num_beams == 1 and config.repetition_penalty == 1.0,"Effective source greedy defaults")
    return dict(schema="maomi-indextranslate-bounded-v1",repo="IndexTeam/Index-Translate-2B",revision=REV,
         clientRevision="8af349574b96a14f998b076e8df2f2028eb13f91",clientSha256=CLIENT_SHA,
         defaultSource="en",defaultTarget="zh",languages=client["LANG_NAMES"],languageMatching="Python lower on accepted code strings, no strip; no OrdinalIgnoreCase expansion",
         optionalSource=["null","empty","auto case-insensitive"],unknownSource="Rejected; official arbitrary source-name fallback deliberately outside closed profile",
         features=["one independent user text"],excluded=["constraints","glossary","instruction","history","system","image","video","vision","MTP","raw checkpoint"],
         normalization="Tokenizer Rust NFC after literal added-token matching; Python text.strip before plain prompt; raw source retained separately",
         bounds=dict(rawUtf8Bytes=65536,normalizedNfcUtf8Bytes=262144,formattedInputIds=512,minNewTokens=1,maxNewTokens=160,maxForwardedTokens=671,ropeRows=672),
         sourceCount="SourceTokenCount = effective tokenizer encoding of Python-stripped source without special injection; RawSourceTokenIds separately frozen; InputTokenCount = whole formatted prompt",
         counting="Whole=prompt+generated; generated excludes prompt; forwarded=whole[:-1]; fullKV/linear recurrence receives input+generated-1 tokens; final emitted EOS has no forward",
         generation=generation(160),sourceGeneration=json.loads((stage/"generation_config.json").read_bytes()),unresolvedLoadedGeneration=model.generation_config.to_dict(),effectiveSourceGeneration=config.to_dict(),
         forcedPolicy="Explicit bounded override: canonical248044 forced at final allowed slot, including limit1; stop248044/248046",
         cleanup="decode skip_special_tokens=true clean_up_tokenization_spaces=false then official strip_think (split after first </think>, strip, removeprefix<think>, strip)",
         tokenizer=dict(base=248044,merges=247587,originalAdded=22,effectiveAdded=33,effectiveSpellings=248077,modelVocabulary=248320,paddedValid=[248077,248319],
              paddedDecode="empty in both skip/keep; interspersed padded IDs omitted",specialCount=21,nonSpecialAddedCount=12,invalidNativeIds="reject negative or>=248320",
              effectiveConstructor="Qualified Transformers5.6 Qwen2Tokenizer rebuilds pre-tokenizer regex WITHOUT original JSON M category; actual effective JSON is authoritative"),
         math=dict(layers=24,hidden=2048,ff=6144,fullSourceLayers=[3,7,11,15,19,23],compactCoreLayers=list(range(6)),fullQHeads=8,fullKVHeads=2,fullHeadDim=256,
              fullQGate="q_proj4096 reshape[heads8,512], split each head into query256/gate256",qkNorm="1+weight, before RoPE",
              partialRopeChannels=64,partialRotation="rotate_half within first64 split32; remaining192 unchanged",ropeParameters=model.config.text_config.rope_parameters,
              fullCache="F32 head-major [1,2,tokens,256]; K QK-normalized and first64 RoPE-rotated; V unrotated",
              linearHeads=16,linearHeadDim=128,convState=[1,6144,4],recurrentState=[1,16,128,128],linearStateBytes=20643840,
              ordinaryNorm="1+weight",linearGatedNorm="directweight then silu(z)",linearL2="rsqrt(sum squares+1e-6)",linearDecay="F32 -exp(A_log)*softplus(a+dt_bias)",
              recurrence="q/=sqrt128; state*=exp(g); delta=(v-sum(state*k))*beta; state+=k outer delta; out=sum(state*q)"),
         supportedPrefill="Original Torch fallback chunk_gated_delta_rule chunk64 followed by one-token recurrent decode; prospective fixed native target before formal source generation",
         incrementalPrefill="Entirely one-token source prefill is separately frozen and compared on all60 complete sequences; diagnostic alternative is not automatically native support",
         manualPositionPolicy="Explicit four text rows arange(prior,prior+inputLength), matching HF generation preparation; total-length cached attention mask remains all ones. Do not let automatic multimodal position preparation reuse full cached mask positions for a one-token call.",
         precision="Source BF16 bytes widened exactly; F32 CPU activations/state; highest matmul precision; eager full attention; unchanged Torch linear fallback",
         nativeNumericalGate=dict(maxAbsoluteError=0.003,completeChunkSourceSequenceAgreement=1.0,scope="Full frozen arrays plus60 complete requests; fixed before any C# output"))

def forward(model,ids,cache=None):
    prior = 0 if cache is None else cache.get_seq_length()
    return model(input_ids=torch.tensor([ids],dtype=torch.long),attention_mask=torch.ones((1,prior+len(ids)),dtype=torch.long),
                 position_ids=torch.arange(prior,prior+len(ids)).view(1,1,-1).expand(4,1,-1),past_key_values=cache,use_cache=True,logits_to_keep=1)

def call_record(ids,total):
    return dict(inputIds=ids.copy(),attentionMaskLength=total,cacheCount=total,positionIds=[list(range(total-len(ids),total))]*4)

def manual(tok,model,client,row,limit,incremental=False):
    ids = row["promptIds"].copy()
    cache = None
    forwarded = []
    calls = []
    if incremental:
        for tid in ids[:-1]:
            out = forward(model,[tid],cache)
            cache = out.past_key_values
            forwarded.append(tid)
            calls.append(call_record([tid],len(forwarded)))
        inputs = ids[-1:]
    else:
        inputs = ids.copy()
    evolution = []
    for step in range(limit):
        out = forward(model,inputs,cache)
        cache = out.past_key_values
        forwarded.extend(inputs)
        calls.append(call_record(inputs,len(forwarded)))
        logits = out.logits[0,-1]
        require(logits.dtype == torch.float32 and bool(torch.isfinite(logits).all()),"Invalid source logits")
        raw = int(logits.argmax())
        top = torch.topk(logits,2)
        forced = step+1 == limit
        token = 248044 if forced else raw
        ids.append(token)
        evolution.append(dict(step=step+1,rawArgmax=raw,emitted=token,forcedEos=forced,topIds=top.indices.tolist(),topValues=top.values.tolist(),cacheCount=cache.get_seq_length()))
        require(cache.get_seq_length() == len(forwarded),"Actual cache count")
        if token in (248044,248046):
            break
        inputs = [token]
    n = len(row["promptIds"])
    require(forwarded == ids[:-1] and ids[-1] in (248044,248046),"Final EOS no own forward")
    decoded = tok.decode(ids[n:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(tokenIds=ids,generatedTokenIds=ids[n:],forwardIds=forwarded,forwardCalls=calls,greedyEvolution=evolution,
         inputCount=n,sourceTokenCount=len(row["sourceIds"]),rawSourceTokenCount=len(row["rawSourceIds"]),generatedCount=len(ids)-n,
         cacheCount=cache.get_seq_length(),forcedEosProcessorApplied=forced,decodedBeforeCleanup=decoded,output=client["strip_think"](decoded))

def predict(tok,model,client,text,src="en",target="zh",limit=160,evidence=None):
    row = prompt(tok,client,text,src,target)
    hf_calls = []
    def observe(module,args,kwargs):
        inputs,mask = kwargs["input_ids"],kwargs["attention_mask"]
        cache = kwargs.get("past_key_values")
        prior = 0 if cache is None else cache.get_seq_length()
        require(tuple(mask.shape) == (1,prior+inputs.shape[1]) and bool((mask == 1).all()),"HF explicit all-ones total mask")
        positions = kwargs["position_ids"]
        require(list(positions.shape) == [4,1,inputs.shape[1]],"HF resolved text position shape")
        record = call_record(inputs[0].tolist(),prior+inputs.shape[1])
        require(positions[:,0].tolist() == record["positionIds"],"HF resolved position sequence")
        hf_calls.append(record)
    hook = model.register_forward_pre_hook(observe,with_kwargs=True)
    try:
        inputs = torch.tensor([row["promptIds"]])
        hf = model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),**generation(limit))[0].tolist()
    finally:
        hook.remove()
    if evidence:
        decoded = tok.decode(hf[len(row["promptIds"]):],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        dump(Path(str(evidence)+"-hf.json"),dict(**row,wholeIds=hf,forwardCalls=hf_calls,decodedBeforeCleanup=decoded,output=client["strip_think"](decoded)))
    chunk = manual(tok,model,client,row,limit)
    if evidence:
        dump(Path(str(evidence)+"-chunk.json"),chunk)
    require(hf == chunk["tokenIds"] and hf_calls == chunk["forwardCalls"],"HF/manual complete IDs/forward-mask/count sequence mismatch")
    incr = manual(tok,model,client,row,limit,incremental=True) if limit != 1 else None
    if evidence and incr:
        dump(Path(str(evidence)+"-incremental.json"),incr)
    return dict(**row,**chunk,hfGenerateExact=True,hfForwardCalls=hf_calls,incrementalPrefill=incr,
                chunkIncrementalCompleteSequenceEqual=incr is None or chunk["tokenIds"] == incr["tokenIds"],
                chunkIncrementalOutputEqual=incr is None or chunk["output"] == incr["output"])

def numerics(out,tok,model,modeling,client):
    arrays = {}
    phase = "prefill"
    def save(name,t):
        if not isinstance(t,torch.Tensor):
            return
        require(bool(torch.isfinite(t).all()),"Nonfinite numeric "+name)
        arrays[name] = t.detach().clone()
    hooks = []
    used_parameters = set()
    usage_hooks = []
    for module_name,module in model.named_modules():
        owned = [module_name+"."+name for name,_ in module.named_parameters(recurse=False)]
        if owned:
            def used(m,args,result,names=owned):
                used_parameters.update("model.language_model.embed_tokens.weight" if n == "lm_head.weight" else n for n in names)
            usage_hooks.append(module.register_forward_hook(used))
    prefix = "model.language_model"
    for name,module in model.named_modules():
        selected = name in (prefix+".embed_tokens",prefix+".norm") or any(name.startswith(prefix+f".layers.{i}.") for i in (0,3,23))
        if selected and (name.endswith(("norm","proj","conv1d","layernorm")) or name in (prefix+".embed_tokens",prefix+".norm")):
            def observe(m,args,result,n=name):
                if args:
                    save(phase+"."+n+".input",args[0])
                if len(args) > 1:
                    save(phase+"."+n+".gate",args[1])
                save(phase+"."+n+".output",result)
            hooks.append(module.register_forward_hook(observe))
    def rope_hook(m,args,result):
        save(phase+".rope.positionIds",args[1])
        save(phase+".rope.cos",result[0])
        save(phase+".rope.sin",result[1])
    hooks.append(model.model.language_model.rotary_emb.register_forward_hook(rope_hook))
    ids = prompt(tok,client,"Hello, world!")["promptIds"]
    first = forward(model,ids)
    for hook in usage_hooks:
        hook.remove()
    text,vision,mtp = expected_schema()
    require(used_parameters == set(text),"Observed parameter-owning module calls exactly text set; no vision/MTP")
    dump(out/"observed-text-usage.json",dict(inputIds=ids,usedCanonicalParameterNames=sorted(used_parameters),
         unusedOriginalVision=sorted(vision),omittedOriginalMtp=sorted(mtp),tiedHeadCanonicalized=True,
         method="Observation-only forward hooks on all parameter-owning modules; no neural computation replaced; A_log/dt_bias owned by observed linear module"))
    save("prefill.logits",first.logits[0,-1])
    def caches(label,cache):
        linear_bytes = 0
        full_count = 0
        for i,layer in enumerate(cache.layers):
            for attr in ("keys","values","conv_states","recurrent_states"):
                value = getattr(layer,attr,None)
                if isinstance(value,torch.Tensor):
                    require(value.dtype == torch.float32,"State precision")
                    save(f"{label}.cache.{i}.{attr}",value)
                    if attr in ("conv_states","recurrent_states"):
                        linear_bytes += value.numel()*4
            if i%4 == 3:
                require(list(layer.keys.shape) == [1,2,cache.get_seq_length(),256],"Full cache shape")
                full_count += 1
            else:
                require(list(layer.conv_states.shape) == [1,6144,4] and list(layer.recurrent_states.shape) == [1,16,128,128],"Linear state shape")
        require(linear_bytes == 20643840 and full_count == 6,"Full state inventory")
    caches("prefill",first.past_key_values)
    # Explicitly reconstruct partial-RoPE K and full Q/gate from observed source
    # projection/norm tensors; prove actual cache is rotated rather than PLaMo layout.
    for i in (3,23):
        base = f"prefill.{prefix}.layers.{i}.self_attn."
        qgate = arrays[base+"q_proj.output"].view(1,len(ids),8,512)
        q,gate = qgate.chunk(2,dim=-1)
        save(base+"interleavedQ",q)
        save(base+"interleavedGate",gate)
        k = arrays[base+"k_norm.output"].transpose(1,2)
        q = arrays[base+"q_norm.output"].transpose(1,2)
        qr,kr = modeling.apply_rotary_pos_emb(q,k,arrays["prefill.rope.cos"],arrays["prefill.rope.sin"])
        save(base+"qAfterPartialRope",qr)
        save(base+"kAfterPartialRope",kr)
        save(base+"sigmoidGate",gate.sigmoid())
        require(torch.equal(kr,arrays[f"prefill.cache.{i}.keys"]) and torch.equal(kr[...,64:],k[...,64:]),"Actual partial rotated K cache")
    phase = "decode"
    chosen = int(first.logits.argmax())
    second = forward(model,[chosen],first.past_key_values)
    save("decode.logits",second.logits[0,-1])
    caches("decode",second.past_key_values)
    for hook in hooks:
        hook.remove()
    phase = "fullprefix"
    full = forward(model,ids+[chosen])
    save("fullprefix.logits",full.logits[0,-1])
    caches("fullprefix",full.past_key_values)
    cache = None
    for tid in ids:
        incr = forward(model,[tid],cache)
        cache = incr.past_key_values
    save("incremental.logits",incr.logits[0,-1])
    caches("incremental",cache)
    differences = []
    for label in ("fullprefix","incremental"):
        target = "decode" if label == "fullprefix" else "prefill"
        for name,t in list(arrays.items()):
            if name.startswith(label+".cache."):
                other = arrays[target+name[len(label):]]
                differences.append(dict(first=name,second=target+name[len(label):],maxAbs=float((t-other).abs().max())))
    full_error = float((second.logits-full.logits).abs().max())
    incr_error = float((first.logits-incr.logits).abs().max())
    require(full_error <= 0.003 and incr_error <= 0.003 and int(second.logits.argmax()) == int(full.logits.argmax()),"Numeric path gate")
    numeric = out/"numeric"
    numeric.mkdir()
    manifest = {}
    for name,t in arrays.items():
        file = name+(".i64" if t.dtype == torch.int64 else ".f32")
        require(t.dtype in (torch.float32,torch.int64),"Numeric tensor dtype")
        write(numeric/file,raw_tensor(t))
        manifest[name] = dict(file="numeric/"+file,shape=list(t.shape),dtype="I64" if t.dtype == torch.int64 else "F32",**identity(numeric/file))
    dump(out/"numerics.json",dict(inputIds=ids,firstId=chosen,secondId=int(second.logits.argmax()),checkpoints=manifest,
         cachedFullPrefixLogitMaxAbs=full_error,chunkIncrementalLogitMaxAbs=incr_error,stateDifferences=differences,
         allSixFullKvAndEighteenConvRecurrent=True,gateMaxAbsoluteError=0.003,
         interpretation="Observational hooks only; complete original source tensors. Full K is rotated head-major; final EOS has no own state."))
    print("Numeric tensors frozen",len(manifest),"chunk/incr",incr_error,"cached/full",full_error,flush=True)

def export_model(out,stage,tok,model,spec):
    h,base = header(stage/"model.safetensors")
    text,vision,mtp = validate_header(h)
    from safetensors import safe_open
    state = model.state_dict()
    with safe_open(stage/"model.safetensors",framework="pt",device="cpu") as tensors:
        for name in text:
            require(torch.equal(tensors.get_tensor(name).float(),state[name]),"Exact widened source weight "+name)
    aux = {}
    rb = model.model.language_model.rotary_emb
    positions = torch.arange(672).view(1,1,-1).expand(3,1,-1)
    cos,sin = rb(torch.empty(1,dtype=torch.float32),positions)
    require(cos.shape == sin.shape == (1,672,64),"Resolved partial RoPE")
    for name,value in (("cos",cos[0]),("sin",sin[0]),("inv_freq",rb.inv_freq),("position_ids",positions)):
        aux["maomi.rope."+name] = ("I64" if value.dtype == torch.int64 else "F32",list(value.shape),raw_tensor(value))
    for name,file in (("effective_tokenizer_json","effective-tokenizer.json"),("nfc_tables_json","nfc-tables.json"),("scalar_categories_json","scalar-categories.json"),("scalar_case_maps_json","scalar-case-maps.json")):
        blob = (out/file).read_bytes()
        aux["maomi.tokenizer."+name] = ("I8",[len(blob)],blob)
    for name,blob in (("maomi.profile_json",encoded(spec)),("maomi.languages_json",encoded(spec["languages"])),
         ("maomi.prompt_template_utf8",tok.chat_template.encode("utf8")),
         ("maomi.python_whitespace_i32",struct.pack("<"+"i"*29,*[i for i in range(0x110000) if not 0xd800 <= i <= 0xdfff and chr(i).isspace()]))):
        aux[name] = ("I8",[len(blob)],blob)
    newh = {}
    offset = 0
    for name in sorted(set(text)|set(aux)):
        if name in aux:
            dtype,shape,blob = aux[name]
            size = len(blob)
        else:
            dtype,shape = "BF16",text[name]
            size = math.prod(shape)*2
        newh[name] = dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+size])
        offset += size
    raw = json.dumps(newh,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf8")
    raw += b" "*((-len(raw))%8)
    NATIVE.mkdir(exist_ok=True)
    staging = NATIVE/(".reference-v1-"+os.urandom(6).hex())
    staging.mkdir()
    path = staging/"model.safetensors"
    with path.open("xb") as dest,(stage/"model.safetensors").open("rb") as src:
        dest.write(struct.pack("<Q",len(raw)))
        dest.write(raw)
        for name in sorted(newh):
            if name in aux:
                dest.write(aux[name][2])
            else:
                a,b = h[name]["data_offsets"]
                src.seek(base+a)
                remaining = b-a
                while remaining:
                    chunk = src.read(min(4*1024*1024,remaining))
                    require(bool(chunk),"Truncated source")
                    dest.write(chunk)
                    remaining -= len(chunk)
        dest.flush()
        os.fsync(dest.fileno())
    # Independent JSON header/readback; compare every retained original byte,
    # every auxiliary byte, exact header names/shapes/offsets, then safe_open.
    back,backbase = header(path)
    require(back == newh and not (set(back)&(set(vision)|set(mtp))),"Strict text-only export schema")
    retained = {}
    with path.open("rb") as derived,(stage/"model.safetensors").open("rb") as src:
        for name,shape in text.items():
            a,b = h[name]["data_offsets"]
            src.seek(base+a)
            derived.seek(backbase+back[name]["data_offsets"][0])
            remaining,sha = b-a,hashlib.sha256()
            while remaining:
                chunk = src.read(min(4*1024*1024,remaining))
                require(chunk == derived.read(len(chunk)),"Export neural byte mismatch "+name)
                sha.update(chunk)
                remaining -= len(chunk)
            retained[name] = dict(dtype="BF16",shape=shape,bytes=b-a,sha256=sha.hexdigest(),byteExact=True)
        for name,(_,_,blob) in aux.items():
            derived.seek(backbase+back[name]["data_offsets"][0])
            require(derived.read(len(blob)) == blob,"Export auxiliary readback "+name)
    with safe_open(path,framework="pt",device="cpu") as tensors:
        require(set(tensors.keys()) == set(back),"Independent Safetensors readback keys")
        for name in text:
            require(torch.equal(tensors.get_tensor(name).float(),state[name]),"Independent tensor readback "+name)
    meta = dict(schema="maomi-indextranslate-derived-v1",sourceFile=identity(stage/"model.safetensors"),derivedFile=identity(path),
         neuralTensors=retained,neuralElements=1881825088,excludedVisionNames=sorted(vision),excludedMtpNames=sorted(mtp),
         auxiliaries={n:dict(dtype=v[0],shape=v[1],bytes=len(v[2]),sha256=hashlib.sha256(v[2]).hexdigest()) for n,v in aux.items()},
         noNeuralTransform=True,profileSha256=hashlib.sha256(encoded(spec)).hexdigest(),sourceRevision=REV,sourceCatalogSha256=CAT_SHA)
    dump(staging/"export-manifest.json",meta)
    target = NATIVE/"reference-v1"
    require(not target.exists(),"Derived target exists")
    os.rename(staging,target)
    dump(out/"export-manifest.json",dict(**meta,path=str(target/"model.safetensors"),manifest=identity(target/"export-manifest.json")))
    print("Text-only BF16 export every tensor byte checked",len(text),flush=True)

def build(out,stage,tok,model,modeling,client,receipt,work):
    spec = profile(stage,tok,model,client)
    dump(out/"profile.json",spec)
    # Profile and explicit target semantics are frozen BEFORE all source forwards.
    codec.build(out,stage,tok,client)
    numerics(out,tok,model,modeling,client)
    corpus = [json.loads(v) for v in CORPUS.read_bytes().splitlines()]
    require(len(corpus) == len({r["id"] for r in corpus}) == 56,"Unchanged corpus56")
    requests = [dict(truth=r,text=r["source"],src="en",target="zh") for r in corpus]
    requests += [dict(truth=None,text=corpus[-1]["reference"],src="zh",target=t) for t in ("en","ja","fr","de")]
    predictions,parity,ones = [],[],[]
    for number,request in enumerate(requests,1):
        r = predict(tok,model,client,request["text"],request["src"],request["target"],evidence=out/("request-%02d"%number))
        if request["truth"]:
            r = dict(request["truth"],**{k:v for k,v in r.items() if k != "source"})
            predictions.append(r)
        else:
            parity.append(r)
        dump(out/("prediction-%02d.json"%number),r)
        one = predict(tok,model,client,request["text"],request["src"],request["target"],limit=1,evidence=out/("request-%02d-limit-one"%number))
        require(one["generatedTokenIds"] == [248044] and one["cacheCount"] == one["inputCount"],"Bounded limit1")
        ones.append(one)
        dump(out/("limit-one-%02d.json"%number),one)
        print(number,"generated",r["generatedCount"],"complete chunk/incr",r["chunkIncrementalCompleteSequenceEqual"],r["output"],flush=True)
    flores = [r for r in predictions if r["id"].startswith("flores200-devtest-")]
    require(len(flores) == 48,"Original48 FLORES")
    def score(metric):
        value = metric.corpus_score([r["output"] for r in flores],[[r["reference"] for r in flores]])
        return dict(score=value.score,signature=str(metric.get_signature()))
    quality = dict(sacreBLEU_zh_48=score(sacrebleu.metrics.BLEU(tokenize="zh")),chrF_48=score(sacrebleu.metrics.CHRF(word_order=0)),
         boundaryChecks=[dict(id=r["id"],checks={s:s in r["output"] for s in r["checks"]}) for r in predictions if r["checks"]],
         scope="Original unchanged48 FLORES+8 boundary truth; four multilingual requests have no quality truth")
    dump(out/"predictions.json",dict(translations=predictions,multilingualParityOnly=parity,limitOne=ones,corpus=identity(CORPUS),generation=generation(160),**quality))
    comparisons = [dict(request=i+1,equal=r["chunkIncrementalCompleteSequenceEqual"],outputEqual=r["chunkIncrementalOutputEqual"],
         chunkGeneratedCount=r["generatedCount"],incrementalGeneratedCount=r["incrementalPrefill"]["generatedCount"]) for i,r in enumerate(predictions+parity)]
    dump(out/"prefill-comparison.json",dict(requestCount=60,comparisons=comparisons,completeSequenceEqualCount=sum(r["equal"] for r in comparisons),
         supported="Original chunk64 prefill prospectively fixed; incremental source sequence remains diagnostic regardless of agreement",noThresholdOrQualityAdjustment=True))
    cmd = [sys.executable,"-I","-S","-B",str(TOOLS/"verify.py"),"--negative-controls",str(out)]
    done = subprocess.run(cmd,capture_output=True,text=True)
    dump(out/"negative-controls.json",dict(command=cmd,exitCode=done.returncode,stdout=done.stdout,stderr=done.stderr))
    require(done.returncode == 0,"Evidence mutation controls failed")
    export_model(out,stage,tok,model,spec)
    optimized = []
    for flag in ("-O","-OO"):
        cmd = [sys.executable,"-I","-S","-B",flag,str(TOOLS/"run.py")]
        done = subprocess.run(cmd,capture_output=True,text=True)
        require(done.returncode != 0 and "rejects optimized Python before task I/O" in done.stderr,"Optimized Python bypass")
        optimized.append(dict(command=cmd,exitCode=done.returncode,stdout=done.stdout,stderr=done.stderr))
    history = {}
    for p in RESEARCH.glob("*index*"):
        if p.is_file():
            history[p.name] = dict(path=str(p),**identity(p))
    dump(out/"qualification.json",dict(allTenOriginalsVerified=True,completeSchema632=True,allManualHfCompleteSequencesExact=60,
         limitOneExactCount=60,allOnesAttentionMasks=True,incrementalCompleteSequenceAgreement=sum(r["equal"] for r in comparisons),
         optimizedPython=optimized,history=history,quality=quality,sourceOnly=True,nativeSupport=False,
         loadedImplementationAttestation="Complete pre-import bytes and actual origins before first forward; rechecked after generation and before atomic publication",
         controllerSpecAndQuality="pending"))
