"""Independent CPU baselines. No remote code or pretrained downloads."""
from run import *
import ctypes,traceback
from refmemory import working_set
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
def pin(mask=85):
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(mask))
if __name__=='__main__':pin(1<<16 if 'export' in sys.argv or 'probe' in sys.argv else 85)
import numpy as np
from tokenizers import Tokenizer
from time import perf_counter as now
def path(m):return mini/'onnx/model.onnx' if m==models[1] else lab/(m+'.onnx')
def load(m):
    import torch
    from transformers import AutoModel
    return AutoModel.from_pretrained(str(root/m),local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation='eager').float().eval()
def export(m):
    import torch
    torch.set_num_threads(1)
    if m!=models[1] and not path(m).exists():
        class Encoder(torch.nn.Module):
            def __init__(self):super().__init__();self.m=load(m)
            def forward(self,input_ids,attention_mask):return self.m(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        x=torch.ones((2,8),dtype=torch.long)
        names=['input_ids','attention_mask','hidden']
        torch.onnx.export(Encoder().eval(),(x,x),str(path(m)),opset_version=17,input_names=names[:2],output_names=names[2:],dynamic_axes={n:{0:'batch',1:'length'} for n in names})
    (out/(m+'.onnx.sha256')).write_text(digest(path(m)))
class Reference:
    def __init__(self,m,engine,t):
        self.m=m;self.engine=engine
        self.tok=Tokenizer.from_file(str(root/m/'tokenizer.json'))
        self.tok.no_padding();self.tok.no_truncation()
        if engine=='ort':
            import onnxruntime as ort
            opt=ort.SessionOptions();opt.intra_op_num_threads=t;opt.inter_op_num_threads=1
            self.net=ort.InferenceSession(str(path(m)),opt,providers=['CPUExecutionProvider'])
            self.names=[x.name for x in self.net.get_inputs()]
        else:
            import torch
            torch.set_num_threads(t)
            self.net=load(m)
    def encode(self,s):
        if self.m.startswith('jev'):
            return self.tok.encode(s.strip(),add_special_tokens=False).ids+[151643]
        return self.tok.encode(s).ids
    def forward(self,seq):
        m=self.m
        lengths=[len(x) for x in seq];n=max(lengths)
        x=np.full((len(seq),n),1 if m in [models[3],models[6],models[7]] else 0,dtype=np.int64)
        mask=np.zeros_like(x)
        for i,ids in enumerate(seq):x[i,:len(ids)]=ids;mask[i,:len(ids)]=1
        if self.engine=='ort':
            args={'input_ids':x,'attention_mask':mask,'token_type_ids':np.zeros_like(x)}
            h=self.net.run(None,{k:args[k] for k in self.names})[0]
            v=h[:,0] if m.startswith('bge') else (h*mask[:,:,None].astype('f')).sum(1)/np.array(lengths,dtype='f')[:,None]
            return v/np.linalg.norm(v,axis=1,keepdims=True)
        import torch
        with torch.inference_mode():
            attn=torch.from_numpy(mask)
            args=dict(input_ids=torch.from_numpy(x),attention_mask=attn)
            if m.startswith('jev'):args.update(use_cache=False)
            if m==models[10]:
                # Explicit noncausal additive 4D mask for KaLM on stock Qwen2.
                args['attention_mask']=(1-attn[:,None,None,:].float()).expand(-1,1,n,-1)*torch.finfo(torch.float32).min
            h=self.net(**args).last_hidden_state
            if m.startswith(('bge','granite')):v=h[:,0]
            elif m==models[11]:v=h[torch.arange(len(seq)),attn.sum(1)-1]
            else:v=(h*attn[:,:,None]).sum(1)/attn.sum(1,keepdim=True)
            if m==models[9]:v=torch.nn.functional.layer_norm(v,(v.shape[-1],))
            v=torch.nn.functional.normalize(v)
            if m.startswith('jev'):v=torch.nn.functional.normalize(v)
            return v.numpy()
    def infer(self,texts):
        allids=[self.encode(s) for s in texts];cap=limit(self.m)
        seq=[x if len(x)<=cap else x[:cap-1]+x[-1:] for x in allids]
        return self.forward(seq),seq,[len(x)>cap for x in allids]
def test(ref,mode,b,r=0,t=4,n=0,tag=''):
    m=ref.m
    name=f'{ref.engine}-{m}-{mode}-t{t}b{b}-r{r}'+tag
    if os.getenv('EMBED_RESUME')=='1' and (out/(name+'.time')).exists() and (lab/(name+'.bin')).exists() and (out/(name+'.csv')).exists():return
    data=read(m,mode,r)[:n or None]
    warm=[x for _,x in read(m,'warm')]
    for i in range(0,2 if m.startswith('jev') else 10,b):ref.infer(warm[i:i+b])
    rows=[];vectors=[];tokens={}
    cpu=time.process_time();s=now()
    for i in range(0,len(data),b):
        group=data[i:i+b];a=now()
        y,seq,tr=ref.infer([x for _,x in group])
        e=now()
        for j,(k,_) in enumerate(group):
            rows.append([k,len(seq[j]),tr[j],(a-s)*1000,(a-s)*1000,(e-s)*1000,len(y[j]),max(map(len,seq))-len(seq[j])])
            vectors.append(y[j]);tokens[k]=seq[j]
    elapsed=(now()-s)*1000;used=(time.process_time()-cpu)*1000
    np.array(vectors).astype('<f4').tofile(lab/(name+'.bin'))
    if mode=='help':save(lab/(name+'-tokens.json'),tokens)
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow('key,tokens,truncated,submit,start,end,dim,pad'.split(','));w.writerows(rows)
    rss,peak=working_set()
    (out/(name+'.time')).write_text(f'ms,cpu,steady,peak\n{elapsed},{used},{rss/2**20},{peak/2**20}\n')
    print(name,round(len(rows)*1000/elapsed,2),flush=True)
if __name__=='__main__':
    task=sys.argv[1]
    for i in map(int,sys.argv[2:]):
        m=models[i]
        try:
            if task=='export':export(m);continue
            if task=='probe':
                ref=Reference(m,'torch',1);test(ref,'help',1,t=1,n=3,tag='-probe');continue
            ref=Reference(m,task,4)
            test(ref,'help',1)
            for mode in ['query','doc']:
                for b in [1,8]:
                    for r in range(3 if i<4 else 1):test(ref,mode,b,r,n=(16 if mode=='query' else 4) if i>=10 else 0)
            if task=='ort' or i<4:
                ref=Reference(m,task,1)
                test(ref,'query',1,t=1)
        except Exception:traceback.print_exc()
