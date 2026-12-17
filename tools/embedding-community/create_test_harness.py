"""One-time scaffold retaining the qualified public consumer lifecycle assertions."""
from pathlib import Path
root=Path(__file__).parents[2]
source=root/'tests/Maomi.LLM.Embedding.Families.Tests'
target=root/'tests/Maomi.LLM.Embedding.Community.Tests'
target.mkdir(exist_ok=True)
for filename in ['Program.cs','ReferenceData.cs','LifecycleTests.cs','NegativeTests.cs']:
    text=(source/filename).read_text('utf8')
    for old,new in [('Maomi.LLM.Embedding.Families.Tests','Maomi.LLM.Embedding.Community.Tests'),('Maomi.LLM.Runtime.Models.Embedding.Bert','Maomi.LLM.Runtime.Models.Embedding.Encoders'),('BertEmbeddingProfile','EncoderProfile'),('IBertEmbeddingObserver','IEncoderObserver'),('EmbeddingTextRole','EncoderTextRole')]:text=text.replace(old,new)
    if filename=='LifecycleTests.cs':
        text=text.replace('bge-small-zh-v1.5','all-mpnet-base-v2').replace('e5-small-v2','multilingual-e5-small').replace('Count == 512','Count == 768').replace('Chinese512+English384','MPNet768+Multilingual384')
    if filename=='NegativeTests.cs':
        text=text.replace('bge-small-en-v1.5','paraphrase-multilingual-MiniLM-L12-v2').replace('e5-small-v2','multilingual-e5-small')
        text=text.replace('"tokenizer.json", "vocab.txt"','"tokenizer.json"')
        text=text.replace('            File.WriteAllText(Path.Combine(temporary, "vocab.txt"), "[PAD]\\n"); Reject(EngineError.InvalidModelSchema);\n','')
        text=text.replace('config/tokenizer/vocabulary/weight-schema','config/tokenizer/weight-schema')
    if (target/filename).exists():raise ValueError('Do not overwrite scaffold')
    (target/filename).write_text(text,encoding='utf8')
names=['MultilingualMiniLM','MpNet','MultilingualE5','Nomic','Granite']
families=['multilingualminilm','mpnet','multilinguale5','nomic','granite']
ids=['paraphrase-multilingual-MiniLM-L12-v2','all-mpnet-base-v2','multilingual-e5-small','nomic-embed-text-v1.5','granite-embedding-small-english-r2']
text=(source/'FamilyHost.cs').read_text('utf8')
start=text.index('    internal static readonly string[] Models')
end=text.index('    internal static readonly TimeSpan Watchdog')
switch=lambda pattern:', '.join(f'"{family}" => '+pattern.format(name=name) for name,family in zip(names,families))+', _ => throw new ArgumentException("Unknown family.")'
new='    internal static readonly string[] Models = ['+', '.join('"'+mid+'"' for mid in ids)+'];\n'
new+='    internal static string Family(string id) => id switch { '+', '.join(f'"{mid}" => "{family}"' for mid,family in zip(ids,families))+', _=>throw new ArgumentException("Unknown model.") };\n'
new+='    internal static ModelAdapter Adapter(string id) => Family(id) switch { '+switch('{name}EmbeddingRuntime.Adapter')+' };\n'
new+='''    internal static EngineOptions Options(CpuKernelMode mode=CpuKernelMode.Auto,int cpus=2)=>new()
    { MaxControlledBytes=3L*1024*1024*1024,MaxSessions=8,MaxCpuConcurrency=cpus,CpuKernels=new(){Mode=mode,Fma=FmaMode.Disabled} };
    internal static ModelLoader Loader(string id,EngineOptions? options=null,MemoryBudget? shared=null)
        =>new(options??Options(),shared,new ModelAdapterRegistry(Adapter(id)));
'''
new+='    internal static EncoderProgram Program(LoadedModel model,string id,EncoderOptions? options=null,IEncoderObserver? observer=null)=>Family(id) switch { '+switch('new {name}EmbeddingProgram(model,options,observer)')+' };\n'
new+='    internal static EncoderSession Sync(LoadedModel model,string id,EncoderOptions? options=null)=>Family(id) switch { '+switch('model.Create{name}EmbeddingSession(options)')+' };\n'
new+='    internal static InferenceSession<string,EmbeddingResult> Async(InferenceRuntime runtime,LoadedModel model,string id,EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)=>Family(id) switch { '+switch('runtime.Create{name}EmbeddingSession(model,options,sessionOptions)')+' };\n'
text=text[:start]+new+text[end:]
text=text.replace('Maomi.LLM.Embedding.Families.Tests','Maomi.LLM.Embedding.Community.Tests').replace('using Maomi.LLM.Runtime.Models.Embedding.Bert;','using Maomi.LLM.Runtime.Models.Embedding.Encoders;')
for old in ['Bge','E5','Gte']:text=text.replace('using Maomi.LLM.Runtime.Models.Embedding.'+old+';','')
text='\n'.join('using Maomi.LLM.Runtime.Models.Embedding.'+name+';' for name in names)+'\n'+text
(target/'FamilyHost.cs').write_text(text,encoding='utf8')
(target/(target.name+'.csproj')).write_text('<Project Sdk="Microsoft.NET.Sdk">\n<PropertyGroup><OutputType>Exe</OutputType><TargetFramework>$(MaomiAppFramework)</TargetFramework></PropertyGroup>\n<ItemGroup>'+''.join('<ProjectReference Include="../../src/Maomi.LLM.Runtime.Embedding.'+name+'/Maomi.LLM.Runtime.Embedding.'+name+'.csproj"/>' for name in names)+'</ItemGroup>\n</Project>\n',encoding='utf8')
