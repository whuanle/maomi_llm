from run import *
# Build a separate copy, leaving the measured baseline and the selected candidate untouched.
def trial():
    directory=lab/'trial-tree'
    for p in Path('../../src').glob('*'):
        if p.name.startswith('Maomi.LLM.Runtime.Embedding') or p.name in ('Maomi.LLM.Runtime','ModelKernels'):
            shutil.copytree(p,directory/'src'/p.name,ignore=shutil.ignore_patterns('bin','obj'),dirs_exist_ok=True)
    for p in Path('../..').glob('Directory.Build.*'):shutil.copy2(p,directory/p.name)
    tree=directory/'src/Maomi.LLM.Runtime.Embedding.Encoders'
    # Remove only round-two changes in the scratch copy.
    p=tree/'EncoderMath.cs'
    src=p.read_text()
    a=src.index('            // MPNet has per-distance')
    b=src.index('            if (cls)',a)
    v1=src[:a]+'''            Heads(k,kh,n,false);Heads(v,vh,n,false);
            Attention(qh,kh,vh,ah,n,queryCount,modern&&layer%3!=0);
'''+src[b:]
    v1=v1.replace('BertWorkspace.LayerNorm(s.Math.Kernels.UsesFp32Fma,s.Input','TransformerKernels.LayerNorm(s.Input')
    v1=v1.replace('BertWorkspace.Residual(hidden,projection,residual,ct,kernels.UsesFp32Fma)','TensorOps.AddResidual(hidden,projection,residual,ct)')
    assert 'BertWorkspace.' not in v1 and 'BertPackedAttention.' not in v1
    p.write_text(v1)
    subprocess.run(['dotnet','build','-c','Release','-m:1','-p:NuGetAudit=false','-p:Candidate=true',f'-p:Tree={directory}','-o',lab/'previous'],check=True)
    shutil.copytree(lab/'fast',lab/'trial',dirs_exist_ok=True)
if __name__=='__main__':
    import psutil
    psutil.Process().cpu_affinity([10])
    trial()
    for i in [3,6,8,9,7]:
        for r in range(3):
            for v in (['trial','previous'] if r==1 else ['previous','trial']):
                execute(models[i],'doc',v,1,1,r,n=5,mask='400',flags=['packed'],tag='-ab')
