using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    private static void Admission(string path,long resident,string output)
    {
        var probe=new ProbeAdapter();var loader=Loader(adapter:probe);probe.Budget=()=>loader.Budget.ReservedBytes;
        using(var model=loader.Load(path))
        {
            Check.True(probe.ValidationReserved>=IndexTranslateRuntime.Adapter.ValidationAllowanceBytes,"validation admitted before callback");
            Check.Equal(resident,probe.BuildReserved,"resident admitted before any constant allocation");
            Check.True(probe.ValidationAllocated<IndexTranslateRuntime.Adapter.ValidationAllowanceBytes,"declared validation allocation conservative");
            Check.True((ulong)probe.BuildAllocated<IndexTranslateProfile.ConstructionAllowance,"construction leaves 80 MiB for four cleared state pairs");
            Check.ThrowsEngine(EngineError.UnsupportedProfile,()=>model.AcquireSessionLease(IndexTranslateRuntime.Instance),"exact adapter identity binding");
            using var lease=model.AcquireSessionLease(probe);
            lease.WithTensorBytes(lease.Profile.Slot("model.language_model.embed_tokens.weight"),0,16,static(bytes,_)=>Check.Equal(16,bytes.Length,"mapped BF16 binding"),0);
            Check.Equal(0UL,lease.Profile.SessionWorkspaceBytes,"no legacy workspace");
        }
        Check.Equal(0L,loader.Budget.ReservedBytes,"probe dispose");
        var refusedProbe=new ProbeAdapter();var refused=Loader(adapter:refusedProbe);refusedProbe.Budget=()=>refused.Budget.ReservedBytes;
        using(var blocker=refused.Budget.Reserve(refused.Budget.CapacityBytes-resident+1))
        {
            long blocked=refused.Budget.ReservedBytes;
            Check.ThrowsEngine(EngineError.BudgetExceeded,()=>refused.Load(path),"resident refusal");
            Check.Equal(0,refusedProbe.BuildCalls,"resource refusal occurs before constants");
            Check.Equal(blocked,refused.Budget.ReservedBytes,"resource refusal rolls back only its reservation");
        }
        Check.Equal(0L,refused.Budget.ReservedBytes,"blocker released");
        using(var retry=refused.Load(path))Check.True(retry.ControlledBytes>0,"same loader resource-refusal retry succeeds");
        Check.Equal(0L,refused.Budget.ReservedBytes,"resource-refusal retry cleanup");
        var firstProbe=new ProbeAdapter();var first=Loader(1,firstProbe);
        Check.ThrowsEngine(EngineError.BudgetExceeded,()=>first.Load(path),"parse refusal");Check.Equal(0,firstProbe.ValidationCalls,"parse refusal before validation");
        var faultProbe=new ProbeAdapter{FailBefore=true};var fault=Loader(adapter:faultProbe);faultProbe.Budget=()=>fault.Budget.ReservedBytes;
        Check.Throws<InvalidOperationException>(()=>fault.Load(path),"setup injected fault");Check.Equal(0L,fault.Budget.ReservedBytes,"setup fault cleanup");
        faultProbe.FailBefore=false;faultProbe.CancelConstruction=true;
        Check.Throws<OperationCanceledException>(()=>fault.Load(path),"constant construction cancellation");Check.Equal(0L,fault.Budget.ReservedBytes,"construction cancel rollback");
        Check.True(faultProbe.CancellationAllocated>0,"cancellation happened after constant construction allocation began");
        faultProbe.CancelConstruction=false;faultProbe.FailAfter=true;
        Check.Throws<InvalidOperationException>(()=>fault.Load(path),"post construction fault");Check.Equal(0L,fault.Budget.ReservedBytes,"post construction fault rollback");
        faultProbe.FailAfter=false;
        using(var recovered=fault.Load(path))
        {using var live=recovered.AcquireSessionLease(faultProbe);live.WithConstants(static(c,_)=>Check.Sequence(new[]{9419},c.Tokenizer.Encode("Hello"),"retry after fault/cancel"),0);}
        Check.Equal(0L,fault.Budget.ReservedBytes,"retry final zero");
        Check.Throws<ArgumentException>(()=>new ModelAdapterRegistry(IndexTranslateRuntime.Adapter,new CollisionAdapter()),"same qwen3_5 model type registry collision");
        File.WriteAllText(Path.Combine(output,"callback-measurements.json"),JsonSerializer.Serialize(new{probe.ValidationCalls,probe.BuildCalls,probe.ValidationAllocated,probe.BuildAllocated,probe.ValidationReserved,probe.BuildReserved,refusedBuildCalls=refusedProbe.BuildCalls,cancellationAllocated=faultProbe.CancellationAllocated,finalControlledBytes=fault.Budget.ReservedBytes,scope="Actual synchronous callback cumulative managed allocations. Model-owned constants are admitted before copying/parsing. RSS and cumulative allocations are separate ledgers."},new JsonSerializerOptions{WriteIndented=true}));
        Console.WriteLine("PASS actual callback admission/refusal,fault,cancellation,retry,adapter binding and final controlled zero");
    }
    private sealed class ProbeAdapter():ModelAdapter<IndexTranslateProfile,IndexTranslateConstants>("indexprobe",8*1024*1024,1)
    {
        public override string SafetensorsModelType=>"qwen3_5";
        internal Func<long>? Budget;
        internal int ValidationCalls,BuildCalls;
        internal long ValidationAllocated,BuildAllocated,ValidationReserved,BuildReserved,CancellationAllocated;
        internal bool FailBefore,FailAfter,CancelConstruction;
        protected override IndexTranslateProfile? Validate(ModelValidationContext context,CancellationToken ct)
        {
            ValidationCalls++;ValidationReserved=Budget?.Invoke()??0;long start=GC.GetAllocatedBytesForCurrentThread();
            try{return IndexTranslateProfile.Validate(context,ct);}
            finally{ValidationAllocated=GC.GetAllocatedBytesForCurrentThread()-start;}
        }
        protected override IndexTranslateConstants BuildConstants(IndexTranslateProfile profile,ModelLoadContext context,CancellationToken ct)
        {
            BuildCalls++;BuildReserved=Budget?.Invoke()??0;if(FailBefore)throw new InvalidOperationException("Injected before constants");
            using var cancel=CancellationTokenSource.CreateLinkedTokenSource(ct);
            if(CancelConstruction)cancel.CancelAfter(10);
            long start=GC.GetAllocatedBytesForCurrentThread();
            try
            {
                var result=new IndexTranslateConstants(profile,context,cancel.Token);
                if(FailAfter){result.Dispose();throw new InvalidOperationException("Injected after constants");}
                return result;
            }
            finally{BuildAllocated=GC.GetAllocatedBytesForCurrentThread()-start;if(CancelConstruction)CancellationAllocated=BuildAllocated;}
        }
    }
    private sealed class CollisionAdapter():ModelAdapter<IndexTranslateProfile,IndexTranslateConstants>("qwenocrcollision",0,1)
    {
        public override string SafetensorsModelType=>"qwen3_5";
        protected override IndexTranslateProfile? Validate(ModelValidationContext context,CancellationToken ct)=>throw new NotSupportedException();
        protected override IndexTranslateConstants BuildConstants(IndexTranslateProfile profile,ModelLoadContext context,CancellationToken ct)=>throw new NotSupportedException();
    }
}
