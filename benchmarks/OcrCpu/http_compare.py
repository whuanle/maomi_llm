"""Build the same Kestrel pipeline with the two reference backends. Run without other load."""
from run import A,B,D,R
import os,shutil,subprocess,sys,json,csv,statistics
H=A/'http'
ref=R/'http-src'
dest=R/'http'
def call(*args):
    print(' '.join(map(str,args)), flush=True)
    subprocess.run(list(map(str,args)),check=True)

def build():
    source=R/'host-src'
    ref.mkdir(exist_ok=True)
    for file in source.glob('*.cs'):
        if file.name not in ('Program.cs','Engines.cs','OpenVino.cs'):shutil.copy(file,ref)
    for name in ('Engines.cs','OpenVino.cs'):
        shutil.copy(B/'reference'/name,ref)
    assert 'EnableProfiling' not in (ref/'Engines.cs').read_text()
    (ref/'Aliases.cs').write_text('global using SessionOptions = Microsoft.ML.OnnxRuntime.SessionOptions;')
    shutil.copy(B/'http/LineSchedule.cs',ref)
    proj=(source/'Host.csproj').read_text().replace('Microsoft.NET.Sdk','Microsoft.NET.Sdk.Web').replace(
        '<OutputType>','<ServerGarbageCollection>false</ServerGarbageCollection><OutputType>')
    # The reference cache may be a junction to a different worktree.
    base=source.resolve().parents[1]/'base'
    if base.is_dir():
        from xml.sax.saxutils import escape
        proj=proj.replace('../../base/',escape(base.as_posix())+'/')
    (ref/'OcrHttpReference.csproj').write_text(proj)
    s=(B/'http/Program.cs').read_text().replace('using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;','')
    # The reference build supplies both networks, so it has no v4 assembly.
    if '#if OCR_V4_FP32' in s:
        s=s[:s.index('#if OCR_V4_FP32')]+s[s.index('// Loopback-only'):]
    s=s[:s.index('var loader =')] + """
if (detThreads != 1) throw new ArgumentException("This comparison requires one thread per request");
var clock = Stopwatch.StartNew();
var engine = Environment.GetEnvironmentVariable("OCR_ENGINE")!;
using var networks = new Networks(engine, cores, 1);
var detectors = new ConcurrentQueue<Detector>(networks.Load(config["det"]!, [1,3,640,640], [1,1,640,640])
    .Select(r => new Detector(r)));
var dict = Path.Combine(Path.GetDirectoryName(config["v4"]!)!, "ctc-characters.json");
var chars = System.Text.Json.JsonSerializer.Deserialize<string[]>(File.ReadAllBytes(dict))!;
var sessions = networks.Load(config["v4"]!, [1,3,48,320], [1,40,6625]).Select(r => new Reader(r,chars)).ToArray();
""" + s[s.index('var loadMs ='):]
    s=s.replace('reserved = loader.Budget.ReservedBytes,','engine,').replace(
        'model == "v4" || model == "v6" && v6 is not null','model == "v4"')
    s=s[:s.index('    foreach (var pair in sessions)')] + """
    networks.Dispose();
    Console.WriteLine($"Released: engine={engine}, pixels={pixels.Current}, permits={permits.Current}");
""" + s[s.index('}\n\nstatic double Millis'):]
    s=s.replace('Work(Sessions pair)','Work(Reader pair)').replace(
        '(page.Model == "v4" ? pair.V4 : pair.V6!).Run(LineFit.Prepare(crop), page.Token)','pair.Run(LineFit.Prepare(crop))')
    s=s[:s.index('sealed record Sessions(')]+s[s.index('sealed record Input('):]
    (ref/'Program.cs').write_text(s)
    call('dotnet','build',ref,'-c','Release','-p:NuGetAudit=false','-p:RestorePackagesPath='+str((R/'nuget').resolve()),'-o',dest)
    for f in (R/'host').glob('*.dll'):
        if f.name!='Host.dll' and not (dest/f.name).exists():shutil.copy(f,dest)
    if 'refonly' in sys.argv:return
    call('dotnet','build',B/'http','-c','Release','-p:NuGetAudit=false','-o',H/'release')
    call('dotnet','build','src/Maomi.LLM.Web','-c','Release','-p:NuGetAudit=false','--artifacts-path',H/'web-release')
def matrix(name,engine,mode,threads):
    parent=H/name
    folders=[]
    web=mode=='detect'
    if web:os.environ.pop('DOTNET_ReadyToRun',None)
    else:os.environ['DOTNET_ReadyToRun']='0'
    for r in range(3):
        d=parent/f'{engine}-c8-r{r}'
        folders.append(d)
        if (d/'summary.json').exists():continue
        dll=H/'web-release/bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll' if web else H/'release/OcrHttp.dll'
        args=[]
        if engine in ('ov','ort'):
            os.environ['OCR_ENGINE']=engine
            dll=dest/'OcrHttpReference.dll'
            args=['--v4',D/'rec-static.onnx']
        call(sys.executable,B/'http/run.py','--mode',mode,'--dll',dll,'--out',d,'--round',r,
             '--clients',8,'--threads',threads,*args)
    if engine in ('ov','ort'):
        from data.score import score,load
        labels=load(A/'data/pages.jsonl','test')
        base=load(A/'results/page-base-w4t1b1-r0/rows.jsonl')
        for d in folders:
            report,_=score(labels,load(d/'requests.jsonl'),'page',base)
            (d/'accuracy.json').write_text(json.dumps(report,indent=1))
            print(report['comparison'])
            rows=load(d/'requests.jsonl')
            assert len(rows)==100
            for i,x in rows.items():
                boxes=base[i]['boxes']
                assert x['status']==200 and len(boxes)==len(x['output'])
                for a,b in zip(x['output'],boxes):
                    assert a['text']==b['text'] and all(a['box'][k]==b[k] for k in ('x','y','width','height'))
        return
    call(sys.executable,B/'http/verify.py','--out',parent/'rounds.csv','--serial',
         A/'results/page-base-w4t1b1-r0/rows.jsonl',*folders)
if __name__=='__main__':
    steps=sys.argv[1:] or ['build','web','native','mix','ov','ort']
    if 'build' in steps or 'refonly' in steps:build()
    for e in steps:
        if e=='web':matrix('final-web','detect','detect',4)
        if e=='native':matrix('final-v4','native','v4',1)
        if e=='mix':matrix('final-mix','mix','mix',1)
        if e in ('ov','ort'):matrix('final-'+e+'-clean',e,'v4',1)

