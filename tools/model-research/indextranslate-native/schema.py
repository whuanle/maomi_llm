"""Independent complete original tensor schema, separate from HF diagnostics."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
from common import *
import math

def expected_schema():
    text = {"model.language_model.embed_tokens.weight":[248320,2048],"model.language_model.norm.weight":[2048]}
    shared = {"input_layernorm.weight":[2048],"post_attention_layernorm.weight":[2048],
              "mlp.gate_proj.weight":[6144,2048],"mlp.up_proj.weight":[6144,2048],"mlp.down_proj.weight":[2048,6144]}
    full = {"self_attn.q_proj.weight":[4096,2048],"self_attn.k_proj.weight":[512,2048],"self_attn.v_proj.weight":[512,2048],
            "self_attn.o_proj.weight":[2048,2048],"self_attn.q_norm.weight":[256],"self_attn.k_norm.weight":[256]}
    linear = {"linear_attn.A_log":[16],"linear_attn.dt_bias":[16],"linear_attn.conv1d.weight":[6144,1,4],
              "linear_attn.in_proj_a.weight":[16,2048],"linear_attn.in_proj_b.weight":[16,2048],
              "linear_attn.in_proj_qkv.weight":[6144,2048],"linear_attn.in_proj_z.weight":[2048,2048],
              "linear_attn.norm.weight":[128],"linear_attn.out_proj.weight":[2048,2048]}
    for i in range(24):
        text.update({f"model.language_model.layers.{i}."+n:s for n,s in (shared | (full if i%4 == 3 else linear)).items()})
    vision = {"model.visual.patch_embed.proj.weight":[1024,3,2,16,16],"model.visual.patch_embed.proj.bias":[1024],
              "model.visual.pos_embed.weight":[2304,1024],"model.visual.merger.norm.weight":[1024],"model.visual.merger.norm.bias":[1024],
              "model.visual.merger.linear_fc1.weight":[4096,4096],"model.visual.merger.linear_fc1.bias":[4096],
              "model.visual.merger.linear_fc2.weight":[2048,4096],"model.visual.merger.linear_fc2.bias":[2048]}
    vb = {"attn.proj.weight":[1024,1024],"attn.proj.bias":[1024],"attn.qkv.weight":[3072,1024],"attn.qkv.bias":[3072],
          "mlp.linear_fc1.weight":[4096,1024],"mlp.linear_fc1.bias":[4096],"mlp.linear_fc2.weight":[1024,4096],"mlp.linear_fc2.bias":[1024],
          "norm1.weight":[1024],"norm1.bias":[1024],"norm2.weight":[1024],"norm2.bias":[1024]}
    for i in range(24):
        vision.update({f"model.visual.blocks.{i}."+n:s for n,s in vb.items()})
    mtp = {"mtp.fc.weight":[2048,4096],"mtp.norm.weight":[2048],"mtp.pre_fc_norm_embedding.weight":[2048],"mtp.pre_fc_norm_hidden.weight":[2048]}
    mtp.update({"mtp.layers.0."+n:s for n,s in (shared|full).items()})
    return text,vision,mtp

def validate_header(h):
    text,vision,mtp = expected_schema()
    expected = text|vision|mtp
    require(len(h) == len(expected) == 632 and set(h) == set(expected),"Complete 632-entry source schema")
    for name,shape in expected.items():
        require(h[name]["shape"] == shape and h[name]["dtype"] == "BF16","Source shape/BF16 "+name)
        a,b = h[name]["data_offsets"]
        require(type(a) is int and type(b) is int and a >= 0 and b-a == math.prod(shape)*2,"Source byte extent "+name)
    spans = sorted((v["data_offsets"][0],v["data_offsets"][1]) for v in h.values())
    require(spans[0][0] == 0 and all(a[1] == b[0] for a,b in zip(spans,spans[1:])),"Contiguous nonoverlapping source")
    require([sum(math.prod(s) for s in d.values()) for d in (text,vision,mtp)] == [1881825088,331416576,60828160],"Exact parameter totals")
    return text,vision,mtp

def qualify(stage,model,diagnostics,out):
    import torch
    h,base = header(stage/"model.safetensors")
    text,vision,mtp = validate_header(h)
    require((stage/"model.safetensors").stat().st_size == base+max(v["data_offsets"][1] for v in h.values()),"Source file extent")
    state = model.state_dict()
    require(set(h)-set(state) == set(mtp) and set(state)-set(h) == {"lm_head.weight"},"Exact actual class/header difference")
    require(not any(diagnostics.values()),"Filtered loader diagnostics")
    require(model.lm_head.weight is model.model.language_model.embed_tokens.weight,"Actual tied head identity")
    require(len(list(model.named_parameters())) == 617,"Unique class parameters")
    for name in set(h)&set(state):
        require(list(state[name].shape) == h[name]["shape"] and state[name].dtype == torch.float32 and state[name].device.type == "cpu","Loaded parameter shape/dtype "+name)
    dump(out/"schema.json",dict(originalTensorCount=632,sourceHeader=h,expectedText=text,expectedVision=vision,expectedMtp=mtp,
         usedNeuralNames=sorted(text),loadedButUnusedVisionNames=sorted(vision),classOmittedMtpNames=sorted(mtp),
         classOnlyAliases={"lm_head.weight":"model.language_model.embed_tokens.weight"},tiedHeadObjectIdentity=True,
         filteredDiagnostics={k:sorted(v) for k,v in diagnostics.items()},diagnosticCaveat="^mtp.* is filtered upstream; complete schema independently checked",
         neuralElements=dict(text=1881825088,vision=331416576,mtp=60828160)))
    return text,vision,mtp
