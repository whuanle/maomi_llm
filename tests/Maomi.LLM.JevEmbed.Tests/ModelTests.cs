using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class ModelTests
{
    internal static void Run(string folder,JevEmbedSpec spec,string mode,string suite,string? oneCase,TestReport report)
    {
        string id=Path.GetFileName(folder),path=Assets.Child(folder,"maomi/jevembed-f32.gguf");
        string referenceFolder=Assets.Child(folder,suite=="long"?"maomi/reference-long":"maomi/reference");
        string referencePath=Assets.Child(referenceFolder,"references.json");
        string referenceHash=suite=="long"?(spec.IsQwen3?"bb171aa718ab8bba8aa6937b2290d6b29041824c55a63aa487c3672d27951bbe":"7eaa1a6f8a12cf7bd4fd49894c7f580b56f4b19918e3ec258a745c9f3f1b9f30"):
            spec.IsQwen3?"ecbcd95f834a71aababdce66a8f5cec8d2c0f92ce893c8b7cfa7b04c2f57f625":"35641835b4656b5af1e88743224b29d36c1fba750c59f9beac49627be6815d57";
        using var reference=Assets.Json(referencePath,referenceHash);
        VerifyGates(reference.RootElement.GetProperty("gates"));
        if(oneCase is not null) Program.Require(reference.RootElement.GetProperty("cases").EnumerateArray().Any(c=>c.GetProperty("name").GetString()==oneCase),"No reference case matches --case.");
        string modelHash=Assets.HashFile(path);
        Program.Require(modelHash==(spec.IsQwen3?"1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308":"1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9"),"Frozen model hash differs.");
        var loader=Program.Loader(mode);
        using var scheduler=loader.CpuScheduler;
        report.Models.Add(new() { Profile=spec.Profile,ModelHash=modelHash,ReferenceHash=referenceHash,Arithmetic=Program.Arithmetic(loader),SchedulerConcurrency=scheduler.MaxConcurrency,ActualGemm=loader.Kernels.Mode+"; FMA="+loader.Kernels.UsesFma });
        if(suite is "smoke" or "models" or "all")
        {
            Program.Check(report,id+"/default-budget-rejects",()=>
            {
                var small=new ModelLoader(adapters:new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter,JevEmbedRuntime.Qwen3Adapter));
                Program.Engine(EngineError.BudgetExceeded,()=>small.Load(path).Dispose()); Program.Require(small.Budget.ReservedBytes==0&&small.Budget.ActiveSessions==0,"Budget reject leaked.");
            });
            Program.Check(report,id+"/inspect-and-profile",()=>
            {
                var d=loader.Inspect(path); Program.Require(d.Capability.Compute==SupportStatus.Supported&&d.Profile==spec.Profile&&d.Tensors.Count==spec.LearnedCount+3,"Frozen profile rejected: "+string.Join(";",d.Capability.Issues.Select(x=>x.ObjectName+":"+x.Message))); Program.Require(loader.Budget.ReservedBytes==0,"Inspect leaked.");
            });
        }
        using(var model=loader.Load(path))
        {
            Trace trace=new(report,spec,referenceFolder,id);
            using(var session=JevEmbedSession.Create(model,trace:trace))
            {
                int selected=0;
                foreach(var c in reference.RootElement.GetProperty("cases").EnumerateArray())
                {
                    string name=c.GetProperty("name").GetString()!;
                    if(oneCase is not null&&name!=oneCase) continue;
                    if(suite=="smoke"&&name is not ("hello" or "multilingual")) continue;
                    selected++;
                    Program.Check(report,id+"/quality/"+name,()=>
                    {
                        trace.Begin(c); var result=session.Run(c.GetProperty("text").GetString()!); trace.End();
                        Program.Require(result.TokenCount==c.GetProperty("ids").GetArrayLength()&&result.Truncated==c.GetProperty("truncated").GetBoolean(),"Result token metadata differs.");
                        var actual=result.Vector.ToArray();
                        if (spec.IsQwen3 && (name is "hello" or "multilingual" || suite == "long" || oneCase is not null))
                        {
                            using var fast = model.CreateJevEmbedSession();
                            var unobserved = fast.Run(c.GetProperty("text").GetString()!);
                            Program.Require(unobserved.Vector.SequenceEqual(actual), "Qwen3 last query or RoPE differs from full trace.");
                        }
                        foreach(string vectorProperty in new[] { "vector_f32","official_sdpa_vector_f32" })
                        {
                            var expected=Assets.Floats(referenceFolder,c.GetProperty(vectorProperty),[1,spec.Hidden]);
                            var metric=Assets.Compare(actual,expected,id+"/"+name+"/"+vectorProperty); report.Metrics.Add(metric);
                            Console.WriteLine($"VECTOR {metric.Name} abs={metric.MaxAbs:G9} cos={metric.Cosine:G12} norm={metric.Norm:G12}");
                            Program.Require(metric.MaxAbs<=1e-4&&metric.Cosine>=.99999&&Math.Abs(metric.Norm-1)<=1e-5,"Frozen vector gate failed.");
                        }
                    });
                }
                Program.Require(selected>0,"No reference cases selected.");
            }
            if(suite is "smoke" or "models" or "all")
            {
                Program.Check(report,id+"/wrong-adapter-before-admission",()=>
                {
                    long bytes=loader.Budget.ReservedBytes; int sessions=loader.Budget.ActiveSessions;
                    Program.Engine(EngineError.UnsupportedProfile,()=>model.AcquireSessionLease(new JevEmbedAdapter(spec)).Dispose());
                    Program.Engine(EngineError.UnsupportedProfile,()=>model.AcquireSessionLease(spec.IsQwen3?JevEmbedRuntime.Qwen2:JevEmbedRuntime.Qwen3).Dispose());
                    Program.Require(loader.Budget.ReservedBytes==bytes&&loader.Budget.ActiveSessions==sessions,"Wrong adapter admitted resources.");
                });
                Program.Check(report,id+"/construction-cancel-and-recovery",()=>
                {
                    long bytes=loader.Budget.ReservedBytes;
                    using var cancellation=new CancellationTokenSource(); cancellation.Cancel(); Program.Throws<OperationCanceledException>(()=>JevEmbedSession.Create(model,constructionToken:cancellation.Token));
                    Program.Require(loader.Budget.ReservedBytes==bytes&&loader.Budget.ActiveSessions==0,"Construction rollback leaked.");
                });
                Program.Check(report,id+"/strict-truncation-cancel-and-owned-result",()=>
                {
                    var session=model.CreateJevEmbedSession(new() { RejectTruncation=true });
                    try
                    {
                        using var cancelled=new CancellationTokenSource(); cancelled.Cancel(); Program.Throws<OperationCanceledException>(()=>session.Run("hello",cancelled.Token));
                        Program.Engine(EngineError.InputLimitExceeded,()=>session.Run(string.Join(' ',Enumerable.Repeat("a",1024))));
                        Program.Throws<ArgumentException>(()=>session.Run("hello\uD800"));
                        var owned=session.Run("hello world"); float[] before=owned.Vector.ToArray(); session.Run("");
                        session.Dispose(); session.Dispose(); Program.Require(owned.Vector.SequenceEqual(before),"Owned snapshot changed.");
                        Program.Engine(EngineError.Disposed,()=>session.Run("hello"));
                    }
                    finally { session.Dispose(); }
                    Program.Require(loader.Budget.ActiveSessions==0,"Disposed session leaked.");
                });
                Program.Check(report,id+"/cancel-before-publication-and-recovery",()=>
                {
                    using var cancellation=new CancellationTokenSource(); var cancelTrace=new CancelTrace(cancellation);
                    using var session=JevEmbedSession.Create(model,trace:cancelTrace);
                    Program.Throws<OperationCanceledException>(()=>session.Run("hello",cancellation.Token)); cancelTrace.Enabled=false;
                    Program.Require(session.Run("").Vector.Count==spec.Hidden,"Final-cancel recovery failed.");
                });
            }
        }
        if (mode is "parallel" or "packed" && loader.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2 && oneCase is null)
            Program.Check(report,id+"/parallel",()=>Program.Require(scheduler.HighWaterCompute is > 1 and <= 4 &&
                scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Unexpected CPU usage."));
        Program.Check(report,id+"/final-budget-session-zero",()=>Program.Require(loader.Budget.ActiveSessions==0&&loader.Budget.ReservedBytes==0,"Final budget/session counters nonzero."));
        if(suite is "smoke" or "models" or "all")
        {
            Program.Check(report,id+"/factory-rejects-equivalent-adapter-instance",()=>
            {
                var cloneLoader=new ModelLoader(Program.Options(mode),adapters:new ModelAdapterRegistry(new JevEmbedAdapter(spec)));
                using(var clone=cloneLoader.Load(path))
                {
                    long resident=cloneLoader.Budget.ReservedBytes;
                    Program.Engine(EngineError.UnsupportedProfile,()=>clone.CreateJevEmbedSession().Dispose());
                    Program.Require(cloneLoader.Budget.ReservedBytes==resident&&cloneLoader.Budget.ActiveSessions==0,"Factory admitted another adapter's model.");
                }
                Program.Require(cloneLoader.Budget.ReservedBytes==0,"Wrong-factory test leaked.");
            });
            Program.Check(report,id+"/corrupt-profile-and-small-constants",()=>NegativeSchema.Run(path,spec,loader));
            Program.Check(report,id+"/synthetic-head128-rms-rope-gqa",SyntheticMath);
        }
    }
    private static void VerifyGates(JsonElement g)
    {
        Program.Require(g.GetProperty("vector_max_abs").GetDouble()==1e-4&&g.GetProperty("vector_min_cosine").GetDouble()==.99999&&g.GetProperty("final_hidden_max_abs").GetDouble()==.001&&g.GetProperty("unit_norm_abs").GetDouble()==1e-5&&g.GetProperty("all_finite").GetBoolean(),"Reference gates changed.");
    }
    private static void SyntheticMath()
    {
        Program.Require(Enumerable.Range(0,14).Select(h=>JevEmbedMath.KvHead(h,14,2)).SequenceEqual(new[] {0,0,0,0,0,0,0,1,1,1,1,1,1,1}),"Qwen2 contiguous GQA differs.");
        Program.Require(Enumerable.Range(0,16).Select(h=>JevEmbedMath.KvHead(h,16,8)).SequenceEqual(new[] {0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7}),"Qwen3 contiguous GQA differs.");
        float[] input=Enumerable.Repeat(2f,128).ToArray(),weight=Enumerable.Repeat(3f,128).ToArray(),output=new float[128];
        JevEmbedMath.RmsNorm(input,weight,output,1,128,default); Program.Require(output.All(x=>Math.Abs(x-3)<1e-6),"Head128 RMS differs.");
        float[] heads=new float[128],cos=new float[128],sin=Enumerable.Repeat(1f,128).ToArray(); heads[0]=2; heads[64]=5;
        JevEmbedMath.Rope(heads,cos,sin,1,1,128,default); Program.Require(heads[0]==-5&&heads[64]==2&&heads.Where((_,i)=>i is not (0 or 64)).All(x=>x==0),"Split-half RoPE differs.");
        // Distinct KV values expose modulo-head selection even when all query/key logits are zero.
        float[] q=new float[128],k=new float[128],value=new float[128],attention=new float[128],scores=new float[1];
        float[] perKv=[11,29,47,83,101,131,163,197];
        for(int queryHead=0;queryHead<16;queryHead++)
        {
            value.AsSpan().Fill(perKv[JevEmbedMath.KvHead(queryHead,16,8)]);
            Maomi.LLM.Runtime.Kernels.Scalar.TransformerKernels.Attention(q,k,value,default,attention,scores,1,1,1,128,0,true,1f/MathF.Sqrt(128));
            Program.Require(attention.All(x=>x==perKv[queryHead/2]),"Synthetic GQA/head128 attention differs.");
        }
    }
    private sealed class CancelTrace(CancellationTokenSource cancellation):IJevEmbedTrace
    {
        internal bool Enabled=true;
        public void Tokens(ReadOnlySpan<int> ids,bool truncated,int originalTotal) { }
        public void Hidden(int index,ReadOnlySpan<float> hidden) { }
        public void BeforePublish() { if(Enabled) cancellation.Cancel(); }
    }
    private sealed class Trace(TestReport report,JevEmbedSpec spec,string folder,string prefix):IJevEmbedTrace
    {
        private JsonElement _case; private bool _active; private bool _tokens,_final;
        internal void Begin(JsonElement c) { _case=c; _active=true; _tokens=false; _final=false; }
        internal void End() { Program.Require(_tokens&&_final,"Missing trace boundary."); _active=false; }
        public void Tokens(ReadOnlySpan<int> ids,bool truncated,int originalTotal)
        {
            if(!_active) return; Program.Require(ids.SequenceEqual(TokenTests.Ints(_case,"ids"))&&truncated==_case.GetProperty("truncated").GetBoolean()&&originalTotal==_case.GetProperty("original_total_tokens").GetInt32(),"Exact token/truncation trace failed."); _tokens=true;
            Program.Require(_case.GetProperty("attention_mask").EnumerateArray().All(x=>x.GetInt32()==1),"Reference isn't unpadded.");
        }
        public void Hidden(int index,ReadOnlySpan<float> hidden)
        {
            if(!_active) return;
            string name=_case.GetProperty("name").GetString()!; int tokens=_case.GetProperty("ids").GetArrayLength();
            if(index==spec.Layers)
            {
                foreach(string prop in new[] { "final_hidden","official_sdpa_hidden" })
                {
                    float[] expected=Assets.Floats(folder,_case.GetProperty(prop),[1,tokens,spec.Hidden]);
                    var metric=Assets.Compare(hidden,expected,prefix+"/"+name+"/"+prop); report.Metrics.Add(metric);
                    Console.WriteLine($"HIDDEN {metric.Name} abs={metric.MaxAbs:G9} rms={metric.Rms:G9}");
                    Program.Require(metric.MaxAbs<=.001,"Frozen final hidden gate failed: "+metric.MaxAbs.ToString("G9"));
                }
                _final=true;
            }
            if(name is "hello" or "multilingual" && _case.TryGetProperty("layer_trace",out var layers)&&layers.GetArrayLength()>index)
            {
                var metric=Assets.Compare(hidden,Assets.Floats(folder,layers[index],[1,tokens,spec.Hidden]),prefix+"/"+name+"/layer-"+index); report.Metrics.Add(metric);
                Console.WriteLine($"TRACE {metric.Name} abs={metric.MaxAbs:G9} rms={metric.Rms:G9}");
            }
        }
    }
}
