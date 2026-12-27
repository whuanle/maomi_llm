using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
using var proc = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows()) proc.ProcessorAffinity = (nint)Convert.ToInt32(args[6],16);
double Rss(){proc.Refresh();return proc.WorkingSet64/1048576d;}
var id=args[0];
int workers=int.Parse(args[3]), clients=int.Parse(args[4]);
var dest=args[5];
var lines=File.ReadAllLines(args[2]).Select(x=>x.Split('\t')).Select(x=>(key:x[0],text:Encoding.UTF8.GetString(Convert.FromBase64String(x[1])))).ToArray();
var rows=lines.Where(x=>x.key!="warm").ToArray();
var warm=lines.Where(x=>x.key=="warm").ToArray();
// The startup replay measures engine initialization after reading the same
// input set in every host. Keep process probes outside each timed phase.
bool startup = args.Contains("startup");
var before = Rss();
var sw = Stopwatch.StartNew();
ModelAdapter adapter=id switch
{
    "bge-small-en-v1.5" or "bge-small-zh-v1.5" => BgeEmbeddingRuntime.Adapter,
    "e5-small-v2" => E5EmbeddingRuntime.Adapter,
    "gte-small" => GteEmbeddingRuntime.Adapter,
    "minilm-l6-v2" => MiniLmEmbeddingRuntime.Adapter,
    "multilingual-e5-small" => MultilingualE5EmbeddingRuntime.Adapter,
    "paraphrase-multilingual-MiniLM-L12-v2" => MultilingualMiniLMEmbeddingRuntime.Adapter,
    "all-mpnet-base-v2" => MpNetEmbeddingRuntime.Adapter,
    "granite-embedding-small-english-r2" => GraniteEmbeddingRuntime.Adapter,
    "nomic-embed-text-v1.5" => NomicEmbeddingRuntime.Adapter,
    "jevembed-kalm-mini" => JevEmbedRuntime.Qwen2Adapter,
    "jevembed-qwen3-0.6b" => JevEmbedRuntime.Qwen3Adapter,
    _=>throw new ArgumentException(id)
};
#if CANDIDATE
if (args.Contains("packed")) adapter=id switch
{
    "bge-small-en-v1.5" or "bge-small-zh-v1.5" => BgeEmbeddingRuntime.PackedAdapter,
    "e5-small-v2" => E5EmbeddingRuntime.PackedAdapter,
    "gte-small" => GteEmbeddingRuntime.PackedAdapter,
    "minilm-l6-v2" => MiniLmEmbeddingRuntime.PackedAdapter,
    _=>adapter
};
#endif
var loader=new ModelLoader(new(){MaxControlledBytes=(id.StartsWith("jev")?6L:2L)<<30,MaxCpuConcurrency=System.Numerics.BitOperations.PopCount(Convert.ToUInt32(args[6],16)),CpuKernels=new(){AllowFp32Accumulation=args.Contains("packed")}},adapters:new ModelAdapterRegistry(adapter));
using var cpu=loader.CpuScheduler;
double setupMs = sw.Elapsed.TotalMilliseconds;
sw.Restart();
using var model=loader.Load(args[1]);
double load=sw.Elapsed.TotalMilliseconds, loaded=Rss();
IEmbeddingSession Create(bool reject=false)=>id switch
{
    "bge-small-en-v1.5" or "bge-small-zh-v1.5" => model.CreateBgeEmbeddingSession(new(){RejectTruncation=reject}),
    "e5-small-v2" => model.CreateE5EmbeddingSession(new(){RejectTruncation=reject}),
    "gte-small" => model.CreateGteEmbeddingSession(new(){RejectTruncation=reject}),
    "minilm-l6-v2" => model.CreateMiniLmEmbeddingSession(new(){RejectTruncation=reject}),
    "multilingual-e5-small" => model.CreateMultilingualE5EmbeddingSession(new(){RejectTruncation=reject}),
    "paraphrase-multilingual-MiniLM-L12-v2" => model.CreateMultilingualMiniLMEmbeddingSession(new(){RejectTruncation=reject}),
    "all-mpnet-base-v2" => model.CreateMpNetEmbeddingSession(new(){RejectTruncation=reject}),
    "granite-embedding-small-english-r2" => model.CreateGraniteEmbeddingSession(new(){RejectTruncation=reject}),
    "nomic-embed-text-v1.5" => model.CreateNomicEmbeddingSession(new(){RejectTruncation=reject}),
    "jevembed-kalm-mini" => model.CreateJevEmbedSession(new(){RejectTruncation=reject}),
    "jevembed-qwen3-0.6b" => model.CreateJevEmbedSession(new(){RejectTruncation=reject}),
    _=>throw new ArgumentException(id)
};
sw.Restart();
var sessions=Enumerable.Range(0,workers).Select(_=>Create()).ToArray();
double sessionsMs = sw.Elapsed.TotalMilliseconds;
double session=Rss();
sw.Restart();
var firstResult = sessions[0].Run(warm[0].text);
double first = sw.Elapsed.TotalMilliseconds;
long firstUtcTicks = DateTime.UtcNow.Ticks - DateTime.UnixEpoch.Ticks;
double firstRss = Rss();
for(int i=1;i<warm.Length;i++)sessions[i%workers].Run(warm[i].text);
double warmMs=sw.Elapsed.TotalMilliseconds,hot=Rss();
if(args.Contains("tokens")){
    var trace=new Capture();
    using IEmbeddingSession? inspect=id switch{
        "bge-small-en-v1.5" or "bge-small-zh-v1.5" => BertEmbeddingSession.Create(model,adapter,new BgeEmbeddingProgram(model,null,trace)),
        "e5-small-v2" => BertEmbeddingSession.Create(model,adapter,new E5EmbeddingProgram(model,null,trace)),
        "gte-small" => BertEmbeddingSession.Create(model,adapter,new GteEmbeddingProgram(model,null,trace)),

        "multilingual-e5-small" => EncoderSession.Create(model,adapter,new MultilingualE5EmbeddingProgram(model,null,trace)),
        "paraphrase-multilingual-MiniLM-L12-v2" => EncoderSession.Create(model,adapter,new MultilingualMiniLMEmbeddingProgram(model,null,trace)),
        "all-mpnet-base-v2" => EncoderSession.Create(model,adapter,new MpNetEmbeddingProgram(model,null,trace)),
        "granite-embedding-small-english-r2" => EncoderSession.Create(model,adapter,new GraniteEmbeddingProgram(model,null,trace)),
        "nomic-embed-text-v1.5" => EncoderSession.Create(model,adapter,new NomicEmbeddingProgram(model,null,trace)),
        _=>null
    };
    if(inspect!=null){
        using var tokenlog=new StreamWriter(dest+".tokens");
        foreach(var row in rows){
            inspect.Run(row.text);
            tokenlog.WriteLine($"{row.key}\t{string.Join(',',trace.Ids)}");
        }
    }
}
int batch=args.Contains("batch")?8:1;
InferenceRuntime? runtime=null;
Func<string[],IReadOnlyList<EmbeddingResult>>? many=null;
if(batch>1){
    if(workers!=1) throw new ArgumentException("Batch uses one worker");
    runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,UseDedicatedWorkers=true});
    if(id=="minilm-l6-v2"){
        var session8=runtime.CreateMiniLmBatchSession(model);
        many=texts=>session8.Submit(new MiniLmBatch(texts)).Completion.GetAwaiter().GetResult().Output!;
    }
#if CANDIDATE
    else{
        var session8=id switch{
            "e5-small-v2"=>runtime.CreateE5BatchSession(model),
            "gte-small"=>runtime.CreateGteBatchSession(model),
            _=>runtime.CreateBgeBatchSession(model)
        };
        many=texts=>session8.Submit(new BertBatch(texts)).Completion.GetAwaiter().GetResult().Output!;
    }
#endif
    _=many!(warm.Take(batch).Select(x=>x.text).ToArray());
}

var output=new EmbeddingResult[rows.Length];
var start=new double[rows.Length];var end=new double[rows.Length];var submit=new double[rows.Length];
object gate=new();
int next=0;
ThreadPool.SetMinThreads(16,16); Parallel.For(0,workers,_=>Thread.Sleep(2));
long alloc=GC.GetTotalAllocatedBytes(true);
var t=proc.TotalProcessorTime;
sw.Restart();
if(batch>1){
    for(int i=0;i<rows.Length;i+=batch){
        double a=sw.Elapsed.TotalMilliseconds;
        var texts=rows.Skip(i).Take(batch).Select(x=>x.text).ToArray();
        var res=texts.Length==1?new[]{sessions[0].Run(texts[0])}:many!(texts);
        double b=sw.Elapsed.TotalMilliseconds;
        for(int j=0;j<texts.Length;j++){
            output[i+j]=res[j];submit[i+j]=start[i+j]=a;end[i+j]=b;
        }
    }
}
else

Parallel.For(0,workers,new ParallelOptions{MaxDegreeOfParallelism=workers},w=>{
    while(true){
        int i;
        lock(gate){i=next++;if(i>=rows.Length)return;}
        start[i]=sw.Elapsed.TotalMilliseconds;
        output[i]=sessions[w].Run(rows[i].text);
        lock(gate){
            end[i]=sw.Elapsed.TotalMilliseconds;
            if(clients<rows.Length && clients>0)submit[clients++]=end[i];
        }
    }
});
sw.Stop();
double elapsed=sw.Elapsed.TotalMilliseconds,core=(proc.TotalProcessorTime-t).TotalMilliseconds;
alloc=GC.GetTotalAllocatedBytes(true)-alloc;
long high=loader.Budget.HighWaterBytes;var steady=Rss();double peak=proc.PeakWorkingSet64/1048576d;
if(args.Contains("strict")){
    using var strict=Create(true);
    foreach(int i in Enumerable.Range(0,rows.Length).Where(i=>output[i].Truncated)){
        try{strict.Run(rows[i].text);throw new InvalidOperationException("Accepted overflow");}
        catch(EngineException e) when(e.Code==EngineError.InputLimitExceeded){}
    }
}
if(runtime!=null)runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();
foreach(var s in sessions)s.Dispose();
model.Dispose();
GC.Collect();GC.WaitForPendingFinalizers();GC.Collect();
var unloaded=Rss();if(loader.Budget.ReservedBytes!=0)throw new InvalidDataException("Reservation leak");
if (startup)
{
    File.WriteAllText(dest + ".startup.csv",
        "setupMs,loadMs,sessionsMs,first,firstUtcTicks,tokens,truncated,dim\n" +
        $"{setupMs},{load},{sessionsMs},{first},{firstUtcTicks},{firstResult.TokenCount},{firstResult.Truncated},{firstResult.Vector.Count}\n");
    using var firstFile = new BinaryWriter(File.Create(dest + ".first.bin"));
    foreach (float value in firstResult.Vector) firstFile.Write(value);
}
using var file=new BinaryWriter(File.Create(dest+".bin"));
using var log=new StreamWriter(dest+".csv");
log.WriteLine("key,tokens,truncated,submit,start,end,dim");
for(int i=0;i<rows.Length;i++){
    var r=output[i];
    log.WriteLine($"{rows[i].key},{r.TokenCount},{r.Truncated},{submit[i]:F5},{start[i]:F5},{end[i]:F5},{r.Vector.Count}");
    foreach(var v in r.Vector)file.Write(v);
}
Console.WriteLine("ms,cpu,allocated,before,loadMs,loaded,sessions,warmMs,hot,steady,peak,unloaded,first,firstRss,high");
Console.WriteLine($"{elapsed},{core},{alloc},{before},{load},{loaded},{session},{warmMs},{hot},{steady},{peak},{unloaded},{first},{firstRss},{high}");


sealed class Capture : IBertEmbeddingObserver,IEncoderObserver {
    internal int[] Ids=[];
    public void Tokens(ReadOnlySpan<int> ids,bool truncated)=>Ids=ids.ToArray();
    public void Hidden(int layer,ReadOnlySpan<float> values,int tokens,int width){}
}
