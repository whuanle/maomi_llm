using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.State;

static partial class Suite
{
    internal static void Capacity(string export,string references,string evidence,string source,string sourceIndexSha)
    {
        Directory.CreateDirectory(evidence);
        VerifyIdentity(Path.Combine(references,"task1-release-v2.json"),"48ecb5269a3afca64069ec257bb274e05acf80759191936bffb51d63be10f4f3");
        VerifyIdentity(Path.Combine(source,"index.json"),sourceIndexSha);
        using(var index=Read(source,"index.json"))
            foreach(var file in index.RootElement.GetProperty("files").EnumerateObject())VerifyFile(Path.Combine(source,file.Name),file.Value);
        using var reference=Read(source,"capacity.json");
        var expected=reference.RootElement;
        Check.Equal(512,expected.GetProperty("inputCount").GetInt32(),"source exact input");Check.Equal(160,expected.GetProperty("generatedCount").GetInt32(),"source exact generated");
        var loader=Loader(PlamoProfile.ModelDigest,6L*1024*1024*1024);
        var owner=loader.Load(Path.Combine(export,"model.safetensors"));
        var runtime=owner.CreateInferenceRuntime(new(){MaxSessions=1,MaxQueuedTasks=0,MaxTerminalRecords=2});
        var checking=new CapacityProgram(owner,expected,Path.Combine(source,"kv.f32"));
        try
        {
            var session=runtime.CreateSession(owner,PlamoTranslationRuntime.Adapter,checking,new(){KvCacheLayout=new(16,1,128,671,KvCacheElementType.Float32)});
            var result=session.Submit(new(Text(expected,"source"),Text(expected,"sourceLanguage"),Text(expected,"targetLanguage"))).Completion.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Completed,result.Status,"capacity native completes: "+result.Error);
            AssertFull(expected,result.Output!,"real512/160/671");
            Check.Equal(160,checking.Forwards,"160 actual forwards");Check.Equal(671,session.Snapshot.CachedTokenCount,"committed671");
            File.WriteAllText(Path.Combine(evidence,"output.json"),FullOutput("real-joint-capacity",result.Output!,0,checking.Forwarded).ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
            checking.Capture=false;
            var before=session.Snapshot;session.ResetSession();
            Check.Equal(0,session.Snapshot.CachedTokenCount,"idle reset clears all capacity");Check.True(before.SequenceId!=session.Snapshot.SequenceId,"reset sequence boundary");
            var shortResult=session.Submit(new("Hello, world!")).Completion.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Completed,shortResult.Status,"short request after maximum");
            Check.Sequence(new[]{53901,51145,50017,50358,50007,16},shortResult.Output!.GeneratedTokenIds,"no long-short contamination");
            Check.Equal(30,session.Snapshot.CachedTokenCount,"short actual KV independent");
            session.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        finally{runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();owner.Dispose();checking.Dispose();}
        Check.Equal(0L,loader.Budget.ReservedBytes,"capacity final controlled zero");Check.Equal(0,loader.Budget.ActiveSessions,"capacity final sessionszero");
        File.WriteAllText(Path.Combine(evidence,"result.json"),new JsonObject{["status"]="PASS",["sourceIndexSha256"]=sourceIndexSha,["inputCount"]=512,["generatedCount"]=160,["cacheCount"]=671,["arraysCompared"]=checking.Arrays,["kvMaximumAbsoluteError"]=checking.Maximum,["absoluteGate"]=.003,["all16CompleteWrites"]=true,["forwardIdsExact"]=true,["lastSampleUnforwarded"]=true,["longShortReset"]=true,["finalControlledBytes"]=loader.Budget.ReservedBytes}.ToJsonString());
        Console.WriteLine($"PASS real source/native joint512/160/671 all16 KV arrays={checking.Arrays} max={checking.Maximum:R} final0");
    }
    private sealed class CapacityProgram:InferenceProgram<PlamoTranslationRequest,PlamoTranslationResult>,IDisposable
    {
        private readonly PlamoTranslationProgram _inner;
        private readonly JsonElement _truth;
        private readonly Dictionary<(int,int,string),JsonElement> _arrays;
        private readonly FileStream _kv;
        internal bool Capture=true;internal int Forwards,Arrays;internal double Maximum;internal int[] Forwarded=[];
        internal CapacityProgram(LoadedModel owner,JsonElement truth,string kv)
        {
            _inner=new(owner);_truth=truth;
            _arrays=truth.GetProperty("kv").EnumerateArray().ToDictionary(x=>(x.GetProperty("step").GetInt32(),x.GetProperty("layer").GetInt32(),Text(x,"kind")),x=>x);
            _kv=File.OpenRead(kv);
        }
        public override int WorkspaceBytes=>_inner.WorkspaceBytes;
        public override long OperationStateBytes=>_inner.OperationStateBytes;
        public override long GetInputBytes(PlamoTranslationRequest input)=>_inner.GetInputBytes(input);
        public override InferenceOperation<PlamoTranslationResult> CreateOperation(PlamoTranslationRequest input)=>new Op(this,_inner.CreateOperation(input));
        public void Dispose()=>_kv.Dispose();
        private sealed class Op(CapacityProgram owner,InferenceOperation<PlamoTranslationResult> inner):InferenceOperation<PlamoTranslationResult>
        {
            public override InferenceStep<PlamoTranslationResult> ExecuteStep(InferenceContext context,CancellationToken cancellationToken)
            {
                int before=context.Cache.ValidTokenCount;
                var step=inner.ExecuteStep(context,cancellationToken);
                int after=context.Cache.ValidTokenCount;
                if(owner.Capture && !step.IsComplete)
                {
                    int index=owner.Forwards++;
                    Check.Equal(index==0?0:511+index,before,"capacity transaction begin");
                    Check.Equal(512+index,after,"capacity transaction valid length after complete16 writes");
                    int rows=after-before;
                    byte[] actual=new byte[rows*128*4];
                    for(int layer=0;layer<16;layer++)foreach(string kind in new[]{"K","V"})
                    {
                        var meta=owner._arrays[(index,layer,kind)];Check.Equal(before,meta.GetProperty("past").GetInt32(),"source/native input boundary");
                        Check.Equal(actual.Length,meta.GetProperty("bytes").GetInt32(),"source/native KV extent");
                        if(kind=="K")context.Cache.ReadKeys(layer,before,actual);else context.Cache.ReadValues(layer,before,actual);
                        byte[] expected=new byte[actual.Length];owner._kv.Position=meta.GetProperty("offset").GetInt64();owner._kv.ReadExactly(expected);
                        Check.Equal(Text(meta,"sha256"),Convert.ToHexStringLower(SHA256.HashData(expected)),"frozen source KV segment");
                        var a=MemoryMarshal.Cast<byte,float>(actual);var b=MemoryMarshal.Cast<byte,float>(expected);double maximum=0;
                        for(int i=0;i<a.Length;i++){Check.True(float.IsFinite(a[i]),"finite native KV");maximum=Math.Max(maximum,Math.Abs((double)a[i]-b[i]));}
                        owner.Maximum=Math.Max(owner.Maximum,maximum);owner.Arrays++;
                        Check.True(maximum<=.003,$"capacity KV step{index} layer{layer}{kind} max{maximum:R} exceeds unchanged.003");
                    }
                    int[] ids=new int[after];context.Cache.ReadTokenIds(0,ids);owner.Forwarded=ids;
                    Check.Sequence(Ids(owner._truth,"forwardIds").Take(after),ids,"Core actual forwarded IDs each step");
                    Check.Equal(owner._truth.GetProperty("generatedTokenIds")[index].GetInt32().ToString(System.Globalization.CultureInfo.InvariantCulture),step.Delta,"source/native sampled ID");
                    if(index%16==0)Console.WriteLine($"PASS capacity sample{index+1} KV{after} max={owner.Maximum:R}");
                }
                else if(owner.Capture)Check.Equal(before,after,"publish does not forward final EOS");
                return step;
            }
            public override void Dispose()=>inner.Dispose();
        }
    }
}
