from bench import *
psutil.Process().cpu_affinity([11,13,15])
def build(ver,project='.',tree=Path('../..').resolve()):
    subprocess.run(['dotnet','build',project,'-c','Release','-m:3','-p:NuGetAudit=false','-p:Candidate=true',f'-p:Tree={tree}','--artifacts-path',exp/('obj-'+ver),'-o',exp/ver],check=True)

for ver in sys.argv[1:]:
    if ver=='lean':
        tree=exp/'lean-tree'
        for p in Path('../../src').glob('*'):
            if p.name.startswith('Maomi.LLM.Runtime.Embedding') or p.name in ('Maomi.LLM.Runtime','ModelKernels'):
                shutil.copytree(p,tree/'src'/p.name,ignore=shutil.ignore_patterns('bin','obj'),dirs_exist_ok=True)
        for p in Path('../..').glob('Directory.Build.*'):shutil.copy2(p,tree/p.name)
        p=tree/'src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderPanels.cs'
        key='_eligible[layer.Down.Weight] = true;'
        src=p.read_text()
        assert src.count(key)==1
        p.write_text(src.replace(key,'if (profile.Definition.HiddenSize==384) '+key))
        build(ver,tree=tree)
    elif ver.endswith('-web'):build(ver,'../../src/Maomi.LLM.Web')
    else:build(ver)
