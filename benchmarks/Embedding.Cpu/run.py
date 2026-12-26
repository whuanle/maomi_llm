from prepare import *
import subprocess,base64,random,time,csv
models=['bge-small-zh-v1.5','minilm-l6-v2','bge-small-en-v1.5','multilingual-e5-small','e5-small-v2','gte-small','paraphrase-multilingual-MiniLM-L12-v2','all-mpnet-base-v2','granite-embedding-small-english-r2','nomic-embed-text-v1.5','jevembed-kalm-mini','jevembed-qwen3-0.6b']
gg=['minilm-l6-v2-'+x for x in ['f32','f16','q8_0']]
def lang(m):return 'zh' if m==models[0] else 'en'
def limit(m):return 256 if m.startswith('minilm') else 128 if m==models[6] else 384 if m==models[7] else 1024 if m.startswith('jev') else 512
def render(m,row):
    q=row['role']=='q'
    return (('query: ' if q else 'passage: ') if m in [models[3],models[4]] else ('search_query: ' if q else 'search_document: ') if m==models[9] else '为这个句子生成表示以用于检索相关文章：' if m==models[0] and q else 'Represent this sentence for searching relevant passages: ' if m==models[2] and q else '')+row['text']
def read(m,mode,r=0):
    if mode=='bulk':
        data=read(m,'qa-'+lang(m))[:1000]
        random.Random(1226+r).shuffle(data)
        return data
    if mode=='length':
        cap=limit(m)
        return [(str(n),' '.join(['a']*(n-(1 if cap==1024 else 2)))) for n in sorted({n+i for n in [8,16,32,64,128,256,384,512,1024] if n<=cap for i in [-1,0,1]})]
    p=lab/((mode if mode.startswith("qa-") or mode=="help" else mode+'-'+lang(m))+'.json')
    data=[(k,render(m,x)) for k,x in json.loads(p.read_bytes()).items()]
    if mode in ['query','doc']:random.Random(1226+r).shuffle(data)
    return data
def execute(m,mode,version='base',w=4,c=8,r=0,n=0,mask='55',flags=(),tag=''):
    name=f'{version}-{m}-{mode}-w{w}c{c}-r{r}'+tag
    dest=lab/name
    if os.getenv('EMBED_RESUME')=='1' and all((lab/(name+ext)).is_file() for ext in (['.bin','.csv','.tokens'] if 'tokens' in flags and m in models[:1]+models[2:10] else ['.bin','.csv'])) and (out/(name+'.time')).exists():return
    raw=read(m,mode,r)[:n or None]
    data=[('warm',x) for _,x in read(m,'warm')[:2 if m.startswith('jev') else 10]]+raw
    p=lab/(name+'.tsv')
    p.write_text(''.join(k+'\t'+base64.b64encode(v.encode()).decode()+'\n' for k,v in data))
    model='minilm-l6-v2' if m in gg else m
    path=root/model/(m+'.gguf' if m in gg else 'model.safetensors')
    cmd=['dotnet',lab/version/'Embedding.Cpu.dll',model,path,p,str(w),str(c),dest,mask,*flags]
    if version=='fast':cmd.append('packed')
    if mode=='length':cmd.append('strict')
    print(time.strftime('%H:%M:%S'),name,flush=True)
    result=subprocess.run(cmd,capture_output=True,env=os.environ|{'DOTNET_PROCESSOR_COUNT':'4','DOTNET_TieredCompilation':'0'})
    if result.returncode:
        print(result.stderr.decode(errors='replace')[:1300]);raise RuntimeError(name)
    shutil.copyfile(str(dest)+'.csv',out/(name+'.csv'))
    (out/(name+'.time')).write_bytes(result.stdout)
    print(result.stdout.decode().splitlines()[-1][:90],flush=True)
def quality(v):
    for i,d in [(0,'zh'),(1,'en'),(3,'zh'),(3,'en'),(2,'en'),(6,'en'),(6,'zh')]:
        execute(models[i],'qa-'+d,v)
if __name__=='__main__':
    v=sys.argv[1]
    if 'help' in sys.argv:
        for m in models+gg:
            try:execute(m,'help',v)
            except RuntimeError:continue
    if 'qa' in sys.argv:quality(v)
