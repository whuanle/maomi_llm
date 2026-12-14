"""Independent GGUF 0.19 readback against safetensors bytes, never imports exporter."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import gguf

def require(condition, message):
    """Integrity checks must survive -O, -OO and PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(message)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True); p.add_argument('--gguf-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    pins=json.loads(Path(__file__).with_name('minilm_source.json').read_text(encoding='utf8'))
    for name,(length,sha) in pins['files'].items():
        b=(a.model_dir/name).read_bytes()
        require(len(b)==length and hashlib.sha256(b).hexdigest()==sha, name)
    b=(a.model_dir/'model.safetensors').read_bytes(); n=struct.unpack_from('<Q',b)[0]
    header=json.loads(b[8:8+n]); raw=memoryview(b)[8+n:]
    results=[]
    for precision in ['f32','f16','q8_0']:
        path=a.gguf_dir/f'minilm-l6-v2-{precision}.gguf'; reader=gguf.GGUFReader(str(path))
        byname={t.name:t for t in reader.tensors}; elements=blocks=0; tensors=0
        def string(key): return reader.fields[key].contents()
        require(string('general.architecture')=='maomibert', "Integrity check failed: string('general.architecture')=='maomibert'")
        require(string('maomi.profile')==f'maomi.minilm-l6-v2.{precision}.v1', "Integrity check failed: string('maomi.profile')==f'maomi.minilm-l6-v2.{precision}.v1'")
        require(string('maomi.source_sha256')==pins['files']['model.safetensors'][1], "Integrity check failed: string('maomi.source_sha256')==pins['files']['model.safetensors'][1]")
        require(string('general.license')=='apache-2.0', "Integrity check failed: string('general.license')=='apache-2.0'")
        require(string('maomi.bert_config')==json.dumps(json.loads((a.model_dir/'config.json').read_bytes()),separators=(',',':')), "Integrity check failed: string('maomi.bert_config')==json.dumps(json.loads((a.model_dir/'config.json').read_bytes()),separators=(',',':'))")
        tokenizer=json.loads((a.model_dir/'tokenizer.json').read_bytes())
        require(string('maomi.tokenizer_rules')==json.dumps({k:tokenizer[k] for k in ['normalizer','pre_tokenizer','post_processor','added_tokens']},ensure_ascii=False,separators=(',',':')), "Integrity check failed: string('maomi.tokenizer_rules')==json.dumps({k:tokenizer[k] for k in ['normalizer','pre_tokenizer','post_processor','added_tokens']},ensure_ascii=False,separators=(',',':'))")
        require(reader.fields['tokenizer.ggml.tokens'].contents()==(a.model_dir/'vocab.txt').read_text(encoding='utf8').splitlines(), "Integrity check failed: reader.fields['tokenizer.ggml.tokens'].contents()==(a.model_dir/'vocab.txt').read_text(encoding='utf8').splitlines()")
        for key,value in [('bos',101),('eos',102),('padding',0),('unknown',100)]:
            require(reader.fields[f'tokenizer.ggml.{key}_token_id'].contents()==value, "Integrity check failed: reader.fields[f'tokenizer.ggml.{key}_token_id'].contents()==value")
        require(reader.fields['maomi.max_tokens'].contents()==256, "Integrity check failed: reader.fields['maomi.max_tokens'].contents()==256")
        require(string('tokenizer.ggml.model')=='bert', "Integrity check failed: string('tokenizer.ggml.model')=='bert'")
        require(string('maomi.pooling')=='attention-mask-mean-including-special-tokens-l2-normalized', "Integrity check failed: string('maomi.pooling')=='attention-mask-mean-including-special-tokens-l2-normalized'")
        if precision!='f32':
            require(reader.fields['maomi.schema_version'].contents()==1, "Integrity check failed: reader.fields['maomi.schema_version'].contents()==1")
            require(string('maomi.storage_policy')=='rank2-learned-matrices-including-embeddings-and-pooler;rank1-bias-and-layernorm-f32', "Integrity check failed: string('maomi.storage_policy')=='rank2-learned-matrices-including-embeddings-and-pooler;rank1-bias-and-layernorm-f32'")
        mapping=json.loads(string('maomi.tensor_map')); integer=json.loads(string('maomi.integer_constants'))
        require(len(mapping)==104 and len(byname)==103, 'Integrity check failed: len(mapping)==104 and len(byname)==103')
        require(integer['embeddings.position_ids']=={'logical_shape':[1,512],'dtype':'int64','values':[list(range(512))]}, "Integrity check failed: integer['embeddings.position_ids']=={'logical_shape':[1,512],'dtype':'int64','values':[list(range(512))]}")
        if precision=='q8_0': require(reader.fields['general.quantization_version'].contents()==2, "Integrity check failed: reader.fields['general.quantization_version'].contents()==2")
        for i,(name,item) in enumerate((x for x in header.items() if x[0]!='__metadata__')):
            shape=item['shape']; start,end=item['data_offsets']
            if item['dtype']=='I64':
                require(name=='embeddings.position_ids', "Integrity check failed: name=='embeddings.position_ids'"); continue
            original=np.frombuffer(raw[start:end],dtype='<f4').reshape(shape)
            t=byname[f't{i}']; require(list(t.shape)==list(reversed(shape)), name)
            require(mapping[name]=={'tensor':f't{i}','logical_shape':shape,'source_dtype':'float32'}, "Integrity check failed: mapping[name]=={'tensor':f't{i}','logical_shape':shape,'source_dtype':'float32'}")
            encoded=precision if len(shape)==2 else 'f32'
            expected_type={'f32':0,'f16':1,'q8_0':8}[encoded]
            require(int(t.tensor_type)==expected_type, name)
            actual=t.data.reshape(-1)
            if encoded=='q8_0':
                # Separate package implements reference ggml roundf and dequantization.
                expected=gguf.quants.quantize(original,gguf.GGMLQuantizationType.Q8_0)
                require(np.array_equal(t.data.reshape(expected.shape),expected), f'Q8 encoded mismatch {name}')
                decoded=gguf.quants.dequantize(t.data,gguf.GGMLQuantizationType.Q8_0)
                reference=gguf.quants.dequantize(expected,gguf.GGMLQuantizationType.Q8_0)
                require(np.array_equal(decoded,reference), name)
                blocks+=original.size//32
            elif encoded=='f16':
                # CPython struct half conversion is independent of NumPy exporter cast.
                expected=np.frombuffer(b''.join(struct.pack('<e',float(v)) for v in original.reshape(-1)),dtype='<f2')
                require(np.array_equal(actual.view(np.uint16),expected.view(np.uint16)), f'F16 bits {name}')
            else: require(np.array_equal(actual.view(np.uint32),original.reshape(-1).view(np.uint32)), name)
            require(np.isfinite(actual).all() if encoded!='q8_0' else True, "Integrity check failed: np.isfinite(actual).all() if encoded!='q8_0' else True")
            elements+=original.size; tensors+=1
        results.append({'precision':precision,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tensors':tensors,'elements':elements,'q8_blocks':blocks,'discrepancies':0})
    a.output.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8'); print(json.dumps(results))

if __name__=='__main__': main()
