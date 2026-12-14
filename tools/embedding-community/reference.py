"""Independent local Transformers CPU oracle; never launched by the production packages."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import time

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
import transformers
from transformers import AutoModel
from tokenizers import Tokenizer
from freeze_catalog import FAMILIES

spec=importlib.util.spec_from_file_location('previous_corpus',Path(__file__).parents[1]/'embedding-models/reference.py')
corpus=importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)

def prefix(family,role):
    if family=='multilinguale5':return {'Query':'query: ','Passage':'passage: '}.get(role,'')
    if family=='nomic':return {'Query':'search_query: ','Passage':'search_document: '}.get(role,'')
    return ''

def run(root,lock,output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=True)
    for _,family,mid,limit in FAMILIES:
        entry=next(m for m in lock['models'] if m['id']==mid)
        folder=root/mid
        for asset in entry['files']:
            with (folder/asset['path']).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=asset['sha256']:raise ValueError('Source identity changed: '+str(folder/asset['path']))
        # Execute the pinned tokenizer.json verbatim. AutoTokenizer 5.27 rebuilds some
        # XLM-R pre-tokenizers/added tokens, silently changing whitespace semantics.
        tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
        tokenizer.no_padding()  # Single unpadded request; serialized training padding is not an input contract.
        model=AutoModel.from_pretrained(folder,local_files_only=True,trust_remote_code=False,attn_implementation='eager',dtype=torch.float32).float().cpu().eval()
        data=corpus.records(mid)
        data[11]=('max-bound','Raw',' '.join(['hello']*(limit-2)))
        data[12]=('truncated','Raw',' '.join(['hello']*(limit-1)))
        captures={}
        def capture(layer):
            def hook(_module,_input,output):
                value=output[0] if isinstance(output,tuple) else output
                captures[layer]=value.detach().clone()
            return hook
        hooks=[model.embeddings.register_forward_hook(capture(-1))]
        layers=model.layers if family in ('nomic','granite') else model.encoder.layer
        hooks.extend(layer.register_forward_hook(capture(index)) for index,layer in enumerate(layers))
        if family=='granite':hooks.append(model.final_norm.register_forward_hook(capture(12)))
        result=[]
        for key,role,text in data:
            rendered=prefix(family,role)+text
            tokenizer.no_truncation();all_ids=tokenizer.encode(rendered).ids
            tokenizer.enable_truncation(max_length=limit)
            encoded=tokenizer.encode(rendered)
            tokens=dict(input_ids=torch.tensor([encoded.ids]),attention_mask=torch.tensor([encoded.attention_mask]))
            tick=time.perf_counter()
            with torch.inference_mode():
                computed=model(**tokens,return_dict=True)
                hidden=computed.last_hidden_state
                vector=hidden[:,0,:] if family=='granite' else hidden.sum(dim=1)/hidden.shape[1]
                if family=='nomic':vector=torch.nn.functional.layer_norm(vector,(vector.shape[1],))
                vector=torch.nn.functional.normalize(vector,p=2,dim=1)
            count=tokens['input_ids'].shape[1];width=hidden.shape[2]
            indices=[row*width+col for row in sorted({0,min(1,count-1),count-1}) for col in range(16)]
            samples=[dict(layer=layer,indices=indices,values=value[0].flatten()[indices].tolist()) for layer,value in sorted(captures.items())]
            result.append(dict(key=key,role=role,text=text,ids=tokens['input_ids'][0].tolist(),truncated=len(all_ids)>limit,vector=vector[0].tolist(),hidden=samples,referenceMs=(time.perf_counter()-tick)*1000))
        lookup={r['key']:r for r in result}
        docs=torch.tensor([lookup[f'doc-{i}']['vector'] for i in range(8)])
        queries=torch.tensor([lookup[f'query-{i}']['vector'] for i in range(8)])
        rankings=[sorted(range(8),key=lambda i:(-row[i],i)) for row in (queries@docs.T).tolist()]
        recall=sum(row[0]==i for i,row in enumerate(rankings))/8
        report=dict(schemaVersion=1,model=entry,layers=12,dimensions=width,records=result,retrievalRankings=rankings,retrievalRecallAt1=recall,fixedQualityFloor=.75,
                    reference=dict(torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),device='cpu',computation='F32 eager, native BF16 converted to F32 before execution; local built-in classes, trust_remote_code=False; tokenizers executes pinned tokenizer.json verbatim',threads=2))
        target=output/(mid+'.json')
        if target.exists():raise ValueError('Reference immutable, choose a fresh directory: '+str(target))
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(f'REFERENCE {mid}: records={len(result)} dims={width} recall={recall} max_tokens={max(len(r["ids"]) for r in result)}',flush=True)
        if recall<.75:raise ValueError('Model fails fixed retrieval smoke gate')
        for hook in hooks:hook.remove()
        del model

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('G:/models/maomi-bench'))
    parser.add_argument('--lock',type=Path,default=Path(__file__).with_name('models.lock.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.root,json.loads(args.lock.read_text('utf8')),args.output)
