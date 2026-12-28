"""Rebuild R2 on e7c6d5e and layer the individual R3 experiments in isolated directories."""
from pathlib import Path
import os,shutil,subprocess,sys,zipfile,psutil
here=Path(__file__).resolve().parent
root=here.parents[2]
exp=Path(os.getenv('EMBED_R3','G:/embed-r3')).resolve()
exp.mkdir(parents=True,exist_ok=True)
psutil.Process().cpu_affinity([11,13,15])
def command(*args,cwd=root,**kwargs):
    subprocess.run(args,cwd=cwd,check=True,**kwargs)
def source(name):
    if name=='new':return root
    tree=exp/('src-'+name)
    tree.mkdir()
    archive=exp/(name+'-source.zip')
    command('git','archive','--format=zip','-o',archive,'e7c6d5e950231be8a164a9c569c683d17b966964','src','Directory.Build.props','Directory.Build.targets','global.json','README.md')
    with zipfile.ZipFile(archive) as z:z.extractall(tree)
    with zipfile.ZipFile(here/'baseline.zip') as z:
        command('git','apply','--ignore-space-change','-',cwd=tree,input=z.read('r2.patch'))
    def cp(folder,name):
        path=Path('src')/('Maomi.LLM.'+folder)/name
        shutil.copy2(root/path,tree/path)
    cp('Runtime.Embedding.JevEmbed','JevGqaAttention.cs')
    if name=='sched':cp('Web','EmbeddingDispatcher.cs')
    if name in ('rope','panel','window'):
        enc='Runtime.Embedding.Encoders'
        for file in ('EncoderMath.cs','EncoderPanels.cs','EncoderRotary.cs'):cp(enc,file)
        folder=tree/'src'/('Maomi.LLM.'+enc)
        if name=='rope':
            p=folder/'EncoderPanels.cs'
            s=p.read_text()
            p.write_text(s[:s.index('        // Each Nomic gate')]+s[s.index('    }\n\n    internal bool Eligible'):])
        p=folder/'EncoderMath.cs'
        s=p.read_text()
        a=s.index('            // With at most 65')
        b=s.index('                BertPackedAttention.Run(projectionWorker')
        condition='!local' if name=='rope' else '(!local || n <= 65)'
        s=s[:a]+f'            if (packedAttention && {condition} && !cls)\n'+s[b:]
        if name=='window':
            cp(enc,'EncoderAttention.cs')
            cp('Runtime.Embedding.Shared','BertPackedAttention.cs')
        else:
            a=s.index('                if (projectionWorker.Attention.UsesPackedWindow')
            b=s.index('                Attention(qh',a)
            s=s[:a]+'                Heads(k,kh,n,false);\n                Heads(v,vh,n,false);\n'+s[b:]
        p.write_text(s)
    return tree

if __name__=='__main__':
    for name in sys.argv[1:] or ['old','new','sched','rope','panel','window']:
        assert name in ('old','new','sched','rope','panel','window')
        tree=source(name)
        for web in ([True] if name=='sched' else [False,True] if name in ('new','old') else [False]):
            ver=name+('-web' if web else '')
            project=tree/'src/Maomi.LLM.Web' if web else here.parent
            command('dotnet','build',project,'-c','Release','-m:3','-p:NuGetAudit=false','-p:Candidate=true',f'-p:Tree={tree}','--artifacts-path',exp/('obj-'+ver),'-o',exp/ver)
