using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void Capacity(string export,string source,string output)
    {
        Directory.CreateDirectory(output);Provenance(output);
        using var success=Read(source,"source-success.json");Check.True(success.RootElement.GetProperty("passed").GetBoolean(),"independent source succeeded before native");
        VerifyFile(Path.Combine(source,"capacity.json"),success.RootElement.GetProperty("capacity"));
        VerifyFile(Path.Combine(source,"states.f32"),success.RootElement.GetProperty("states"));
        VerifyFile(Path.Combine(source,"prospective-implementation.json"),success.RootElement.GetProperty("prospective"));
        using var fixture=Read(source,"capacity.json");var row=fixture.RootElement;
        Check.Equal(.003,row.GetProperty("gateMaxAbsoluteError").GetDouble(),"fixed prospective source gate");
        Check.Equal(512,Ids(row,"promptIds").Length,"source exact512");Check.Equal(160,Ids(row,"generatedTokenIds").Length,"source exact160");
        var loader=Loader();using var model=loader.Load(Path.Combine(export,"model.safetensors"));
        using var trace=new CapacityTrace(source,row.GetProperty("stateArrays"));var watch=Stopwatch.StartNew();
        using(var session=IndexTranslateTranslationSession.Create(model,new(),trace))
        {
            var result=session.Run(new(Text(row,"source")));
            Check.Sequence(Ids(row,"tokenIds"),result.TokenIds,"capacity complete672 source sequence");Check.Sequence(Ids(row,"generatedTokenIds"),result.GeneratedTokenIds,"capacity complete160 source sequence");
            Check.Sequence(Ids(row,"forwardIds"),trace.Cached,"capacity complete671 actual Core IDs");
            Check.Equal(Text(row,"output"),result.Text,"capacity source text");Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(),result.SourceTokenCount,"capacity stripped source count");
            Check.Equal(512,result.InputTokenCount,"capacity actual input512");Check.Equal(160,result.GeneratedTokenCount,"capacity actual generated160");Check.Equal(671,result.CacheCount,"capacity actual Core671");
            Check.True(result.ForcedEos && result.ReachedTokenLimit && result.GeneratedTokenIds[^1]==248044,"capacity canonical lastslotEOS");
            Check.Sequence(Enumerable.Range(512,160),trace.CacheCounts,"capacity all160 actual Core valid lengths");
            Check.Equal(160*48,trace.Compared,"capacity every full6 KV plus18 conv/recurrent state on every forward");
            Check.Equal(1,trace.Clears,"capacity all18 linear arrays cleared before completion");
            File.WriteAllText(Path.Combine(output,"capacity-result.json"),JsonSerializer.Serialize(new{result,forwardedIds=trace.Cached,cacheCounts=trace.CacheCounts,seconds=watch.Elapsed.TotalSeconds,comparedArrays=trace.Compared,maxAbs=trace.Maximum}));
            trace.Enabled=false;
            var reset=session.Run(new("Hello, world!"));using var fresh=model.CreateIndexTranslateTranslationSession();var freshHello=fresh.Run(new("Hello, world!"));
            Check.Sequence(freshHello.TokenIds,reset.TokenIds,"same Core session long to short reset matches fresh");
            var different=session.Run(new("The server uses TCP port 8080."));var freshDifferent=fresh.Run(new("The server uses TCP port 8080."));Check.Sequence(freshDifferent.TokenIds,different.TokenIds,"different input same session fresh state");
            File.WriteAllText(Path.Combine(output,"reset-results.json"),JsonSerializer.Serialize(new{reset,freshHello,different,freshDifferent}));
        }
        model.Dispose();Check.Equal(0L,loader.Budget.ReservedBytes,"capacity final controlled zero");Check.Equal(0,loader.Budget.ActiveSessions,"capacity final leases zero");
        File.WriteAllText(Path.Combine(output,"state-maxima.json"),JsonSerializer.Serialize(trace.Maxima));
        File.WriteAllText(Path.Combine(output,"summary.json"),JsonSerializer.Serialize(new{passed=true,input=512,generated=160,actualForwarded=671,arrays=trace.Compared,maxAbs=trace.Maximum,gate=.003,highWaterBytes=loader.Budget.HighWaterBytes,finalControlledBytes=loader.Budget.ReservedBytes,finalLeases=loader.Budget.ActiveSessions,elapsedSeconds=watch.Elapsed.TotalSeconds,scope="Native joint actual capacity; complete source state arrays every forward; shared CPU load, not isolated throughput; offline state comparator storage is harness-owned and outside production controlled ledger."}));
        Console.WriteLine($"PASS REAL JOINT512/160/671 all{trace.Compared} complete source KV/linear states maxabs={trace.Maximum}, reset isolation and final zero");
    }
    private sealed class CapacityTrace:IDisposable,IIndexTranslateTrace
    {
        private readonly FileStream _file;private readonly Dictionary<string,JsonElement> _arrays;private readonly HashSet<string> _seen=[];
        private readonly byte[] _expected=new byte[2*671*256*4];
        internal bool Enabled=true;internal int[] Cached=[];internal readonly List<int> CacheCounts=[];internal int Compared=>_seen.Count;internal int Clears;
        internal readonly Dictionary<string,double> Maxima=[];internal double Maximum=>Maxima.Values.DefaultIfEmpty().Max();
        internal CapacityTrace(string source,JsonElement arrays)
        {_file=File.OpenRead(Path.Combine(source,"states.f32"));_arrays=arrays.EnumerateArray().ToDictionary(e=>$"{e.GetProperty("step").GetInt32()}.{e.GetProperty("layer").GetInt32()}.{Text(e,"kind")}");Check.Equal(7680,_arrays.Count,"source full state inventory");}
        public void ForwardState(int past,int rows,int layer,string kind,ReadOnlySpan<float> values,bool tokenMajor)
        {
            if(!Enabled)return;int step=past==0?0:past-511;string key=$"{step}.{layer}.{kind}";Check.True(_seen.Add(key),"unique actual state "+key);var spec=_arrays[key];
            int bytes=spec.GetProperty("bytes").GetInt32();Check.Equal(bytes,values.Length*4,"complete actual state extent "+key);
            _file.Position=spec.GetProperty("offset").GetInt64();_file.ReadExactly(_expected.AsSpan(0,bytes));var expected=MemoryMarshal.Cast<byte,float>(_expected.AsSpan(0,bytes));double maximum=0;
            for(int i=0;i<values.Length;i++)
            {
                int index=tokenMajor?((i/512)% (past+rows))*256+(i%256)+(i/256%2)*(past+rows)*256:i;
                float e=expected[index],v=values[i];Check.True(float.IsFinite(e)&&float.IsFinite(v),"finite source/native capacity "+key);maximum=Math.Max(maximum,Math.Abs((double)e-v));
            }
            Check.True(maximum<=.003,"fixed source capacity .003 "+key+" actual="+maximum);Maxima[key]=maximum;
        }
        public void CachedInputs(ReadOnlySpan<int> ids)=>Cached=ids.ToArray();
        public void Step(Maomi.LLM.Runtime.Inference.InferenceTaskId id,string stage,int cacheCount){if(Enabled)CacheCounts.Add(cacheCount);}
        public void LinearStateCleared(ReadOnlySpan<float> recurrent,ReadOnlySpan<float> conv)
        {Check.Equal(18*16*128*128,recurrent.Length,"capacity recurrent full18");Check.Equal(18*6144*4,conv.Length,"capacity conv full18");foreach(float v in recurrent)Check.Equal(0f,v,"all recurrent zero");foreach(float v in conv)Check.Equal(0f,v,"all conv zero");Clears++;}
        public void Dispose()=>_file.Dispose();
    }
}
