from bench import *
quality.out=here
data=[]
for version in ['old','old-web','new','new-web','lean','full','v1']:
    for file in sorted((exp/version).glob('*.dll')):
        if file.name.startswith(('Maomi.LLM.Runtime.Embedding','Maomi.LLM.Web.','Embedding.Cpu.')) or file.name=='Maomi.LLM.Runtime.dll':
            data.append(dict(version=version,name=file.name,bytes=file.stat().st_size,sha256=run.digest(file)))
quality.emit('build',data)
