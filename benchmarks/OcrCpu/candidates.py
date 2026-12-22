"""Generate private candidate builds. No changes to the working tree's model packages."""
from pathlib import Path as P
import shutil, subprocess, sys
from run import A,B,run
import json
pc='src/Maomi.LLM.Runtime.Ocr.PaddleCtc'
v4='src/Maomi.LLM.Runtime.Ocr.PpOcrV4/Models/Ocr'
def build(name,block):
    root=A/(name+'-src')
    root.mkdir(exist_ok=True)
    for f in [*P().glob('Directory.*'),P('global.json')]:
        if f.is_file(): shutil.copy(f,root)
    for p in [B/'Runner',P('src/ModelKernels'),P('src/Maomi.LLM.Runtime'),P('src/Maomi.LLM.Runtime.Onnx'),
              *P('src').glob('Maomi.LLM.Runtime.Ocr*'),*P('src').glob('Maomi.LLM.Image*')]:
        shutil.copytree(p,root/p,dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj'))
    p=root/pc/'CompactPointwise.cs'
    s=p.read_text()
    if block:
        old='kernel.Run(cpu, input[..(kept * channels)], bias, output[..(kept * stride)], 1, kept, 1, 1, false, ct);'
        assert old in s
        s=s.replace(old,f"""const int block = {block};
        for (int i=0;i<kept;i+=block)
        {{
            int count=Math.Min(block,kept-i);
            kernel.Run(cpu,input.Slice(i*channels,count*channels),bias,output.Slice(i*stride,count*stride),
                1,count,1,1,false,ct);
        }}""")
        p.write_text(s)
    with (A/(name+'.log')).open('w') as f:
        subprocess.run(['dotnet','build',root/B/'Runner','-c','Release','-o',A/name,'-p:NuGetAudit=false'],stdout=f,check=True)

def sweep():
    for name,n in [('tile48',48),('tile96',96),('tile192',192),('other',0)]:
        build(name,n)
    for r in range(3):
        for e in ['compact','tile48','tile96','tile192'][::1 if r!=1 else -1]:
            for w in [1,4]: run('tile','crop',e,w,r=r,cpus=(2,) if w==1 else (2,4,6,8))
    models=json.loads((A/'validation/models.json').read_text())['models']
    for r in range(3):
        for key,version in [('v3-en','v3'),('v3-zh','v3'),('v5','v5'),('pp-ocrv6-tiny-rec-gguf-f32','v6')]:
            for e in (['base','other'] if r!=1 else ['other','base']):
                run('sweep/'+key,'crop',e,4,r=r,rec=models[key]['entry'],version=version)
if __name__=='__main__': sweep()
