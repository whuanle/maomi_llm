using Maomi.LLM.Runtime.Tests;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

sealed class Profile : ValidatedModelProfile {
    internal Profile(IEnumerable<GgufTensorInfo> tensors,ulong workspace=2048) : base(tensors,256,workspace) { }
}
sealed class Constants : LoadedModelConstants {
    internal int Disposals; internal bool Closed => Disposals!=0;
    public override void Dispose() => Disposals++;
}
sealed class Adapter : ModelAdapter<Profile,Constants> {
    internal Adapter(long allowance=262144,int maximumIssues=8,string architecture="maomijev") : base(architecture,allowance,maximumIssues) { }
    internal int Calls,BuildCalls; internal ModelDiagnostics? SavedDiagnostics; internal Constants? Product;
    internal bool CancelAfterBuild,FailBuild,ShareSlots; internal CancellationTokenSource? Cancellation;
    internal GgufTensorInfo[]? Bindings;
    protected override Profile? Validate(ModelValidationContext context,CancellationToken ct) {
        Calls++; SavedDiagnostics=context.Diagnostics; ct.ThrowIfCancellationRequested();
        GgufTensorInfo[] bindings=Bindings??(ShareSlots?[context.Document.Tensors[0],context.Document.Tensors[0]]:context.Document.Tensors.ToArray());
        Profile profile=new(bindings); if(bindings.Length>0) bindings[0]=null!; return profile;
    }
    protected override Constants BuildConstants(Profile profile,ModelLoadContext context,CancellationToken ct) {
        BuildCalls++;
        context.WithTensorBytes(0,0,1,static(bytes,_)=>CoreProtocolTests.Assert(bytes.Length==1),0);
        ct.ThrowIfCancellationRequested(); if(FailBuild) throw new OutOfMemoryException("builder injection");
        Product=new(); if(CancelAfterBuild) Cancellation!.Cancel(); return Product;
    }
}
sealed class Session(ModelLease lease) : ModelSession(lease) {
    internal void Borrow(WorkspaceArena arena,Action action) { EnterOperation();try { WithWorkspaceBytes(arena,0,1,static(bytes,act)=>{ bytes[0]=19;act();CoreProtocolTests.Assert(bytes[0]==19);},action); } finally {ExitOperation();} }
}
// Public extension-protocol consumers. No internal production adapter or business module is referenced.
public sealed class OverflowProfile : ValidatedModelProfile
{
    public OverflowProfile(IEnumerable<GgufTensorInfo> tensors, ulong constantBytes = 256, ulong workspaceBytes = 2048)
        : base(tensors, constantBytes, workspaceBytes) { }
}
public sealed class OverflowConstants : LoadedModelConstants
{
    public override void Dispose() { }
}
public sealed class ThrowingAdapter : ModelAdapter<OverflowProfile, OverflowConstants>
{
    private readonly bool _throwInValidation;
    private readonly bool _throwInBuild;
    public ThrowingAdapter(bool throwInValidation = false, bool throwInBuild = false)
        : base("maomijev", 262144, 8)
    {
        _throwInValidation = throwInValidation;
        _throwInBuild = throwInBuild;
    }
    public OverflowException ValidationFailure { get; } = new("Distinct synthetic validation overflow.");
    public OverflowException BuildFailure { get; } = new("Distinct synthetic builder overflow.");
    public int ValidationCalls { get; private set; }
    public int BuildCalls { get; private set; }
    protected override OverflowProfile Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        ValidationCalls++;
        if (_throwInValidation) throw ValidationFailure;
        return new(context.Document.Tensors);
    }
    protected override OverflowConstants BuildConstants(OverflowProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        BuildCalls++;
        if (_throwInBuild) throw BuildFailure;
        return new();
    }
}
public sealed class AccountingAdapter(ulong constantBytes, ulong workspaceBytes = 2048)
    : ModelAdapter<OverflowProfile, OverflowConstants>("maomijev", 262144, 8)
{
    public int ValidationCalls { get; private set; }
    public int BuildCalls { get; private set; }
    protected override OverflowProfile Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        ValidationCalls++;
        return new(context.Document.Tensors, constantBytes, workspaceBytes);
    }
    protected override OverflowConstants BuildConstants(OverflowProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        BuildCalls++;
        return new();
    }
}
static class CoreProtocolTests {
    internal static void Assert(bool condition,string message="Assertion failed") { if(!condition) throw new Exception(message); }
    static void Throws<T>(Action action) where T:Exception {try{action();}catch(T){return;}throw new Exception($"Expected {typeof(T).Name}");}
    static void Code(Action action,EngineError code) {try{action();}catch(EngineException e) when(e.Code==code){return;}throw new Exception($"Expected {code}");}
    static void SameException(Action action, OverflowException expected)
    {
        try { action(); }
        catch (Exception actual)
        {
            Assert(ReferenceEquals(actual, expected), $"Expected original OverflowException instance; actual {actual.GetType().Name}.");
            return;
        }
        throw new Exception("Expected the original OverflowException instance.");
    }
    internal static IReadOnlyList<TestCase> All { get; } = BuildTests();
    static IReadOnlyList<TestCase> BuildTests() {
        List<TestCase> tests=[];
        void Case(string name,Action<TestContext> action) => tests.Add(new(name,action));
        Case("empty-registry-format-and-no-execution",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var loader=new ModelLoader();var descriptor=loader.Inspect(fixture);
            Assert(descriptor.Capability.Format==FormatStatus.Valid&&descriptor.Capability.Architecture==SupportStatus.Unsupported);
            Code(()=>loader.Load(fixture),EngineError.UnsupportedArchitecture);Assert(loader.Budget.ReservedBytes==0);

            Assert(typeof(ModelLoader).Assembly.GetManifestResourceNames().Length==0);
        });
        Case("registry-copies-input-and-rejects-duplicates",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();var input=new ModelAdapter[]{a};var registry=new ModelAdapterRegistry(input);input[0]=new Adapter();
            Throws<ArgumentException>(()=>new ModelAdapterRegistry(a,a));Throws<ArgumentException>(()=>new ModelAdapterRegistry(a,new Adapter()));Throws<ArgumentNullException>(()=>new ModelAdapterRegistry([null!]));
            using var model=new ModelLoader(adapters:registry).Load(fixture);using var lease=model.AcquireSessionLease(a);Assert(a.Calls==1);
        });
        Case("adapter-constructor-contract",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            Throws<ArgumentException>(()=>new Adapter(architecture:"Bad-name"));Throws<ArgumentOutOfRangeException>(()=>new Adapter(-1));Throws<ArgumentOutOfRangeException>(()=>new Adapter(maximumIssues:0));
        });
        Case("immutable-schema-profile-exact-identity-before-slot",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();var loader=new ModelLoader(adapters:new(a));using var model=loader.Load(fixture);
            Code(()=>model.AcquireSessionLease(new Adapter()),EngineError.UnsupportedProfile);Assert(loader.Budget.ActiveSessions==0);
            using var lease=model.AcquireSessionLease(a);Assert(lease.Profile.Tensors[0]!=null);Throws<NotSupportedException>(()=>((IList<GgufTensorInfo>)lease.Profile.Tensors).Clear());
        });
        Case("validator-admission-precedes-business-allocation",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            long baseline=new ModelLoader().ParseReservationBytes;var a=new Adapter();var loader=new ModelLoader(new(){MaxControlledBytes=baseline+a.ValidationAllowanceBytes-1},adapters:new(a));
            Code(()=>loader.Load(fixture),EngineError.BudgetExceeded);Assert(a.Calls==0&&loader.Budget.ReservedBytes==0&&loader.Budget.HighWaterBytes==baseline);
        });
        Case("validation-reservation-overflow-is-budget-error",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter=new Adapter(long.MaxValue);var loader=new ModelLoader(adapters:new(adapter));
            var descriptor=loader.Inspect(fixture);
            Assert(descriptor.Capability.Issues.Single().Code==EngineError.BudgetExceeded);
            Assert(adapter.Calls==0&&adapter.BuildCalls==0&&loader.Budget.ReservedBytes==0);
            Code(()=>loader.Load(fixture),EngineError.BudgetExceeded);Assert(adapter.Calls==0&&adapter.BuildCalls==0&&loader.Budget.ReservedBytes==0);
        });
        Case("adapter-validation-overflow-instance-inspect-and-load", testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter = new ThrowingAdapter(throwInValidation: true);
            var loader = new ModelLoader(adapters: new(adapter));
            SameException(() => loader.Inspect(fixture), adapter.ValidationFailure);
            Assert(adapter.ValidationCalls == 1 && adapter.BuildCalls == 0 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
            SameException(() => loader.Load(fixture), adapter.ValidationFailure);
            Assert(adapter.ValidationCalls == 2 && adapter.BuildCalls == 0 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
            Console.WriteLine("validation-overflow original_instance=True inspect_calls=1 load_calls=1 builder_calls=0 reserved=0 sessions=0");
        });
        Case("adapter-builder-overflow-instance-and-finally-cleanup", testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter = new ThrowingAdapter(throwInBuild: true);
            FileStream? handle = null;
            WeightMapping? mapping = null;
            var loader = new ModelLoader(null, null, stream => { handle = stream; return mapping = new(stream); }, adapters: new(adapter));
            Assert(loader.Inspect(fixture).Capability.Compute == SupportStatus.Supported);
            Assert(adapter.ValidationCalls == 1 && adapter.BuildCalls == 0 && loader.Budget.ReservedBytes == 0);
            SameException(() => loader.Load(fixture), adapter.BuildFailure);
            Assert(!ReferenceEquals(adapter.ValidationFailure, adapter.BuildFailure));
            Assert(adapter.ValidationCalls == 2 && adapter.BuildCalls == 1 && handle!.SafeFileHandle.IsClosed);
            Assert(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
            Code(() => mapping!.WithBytes(0, 1, static (_, _) => { }, 0), EngineError.Disposed);
            Console.WriteLine("builder-overflow original_instance=True validation_calls=2 builder_calls=1 mapping_disposed=True stream_closed=True reserved=0 sessions=0");
        });
        Case("core-profile-ledger-overflows-remain-budget-errors", testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            foreach (var limits in new[] { (Constants: ulong.MaxValue, Workspace: 2048UL), (Constants: 256UL, Workspace: ulong.MaxValue) })
            {
                var adapter = new AccountingAdapter(limits.Constants, limits.Workspace);
                var loader = new ModelLoader(adapters: new(adapter));
                Assert(loader.Inspect(fixture).Capability.Issues.Single().Code == EngineError.BudgetExceeded);
                Code(() => loader.Load(fixture), EngineError.BudgetExceeded);
                Assert(adapter.ValidationCalls == 2 && adapter.BuildCalls == 0 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
            }
        });
        Case("core-resident-estimate-overflow-precedes-mapping-and-build", testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter = new AccountingAdapter((ulong)long.MaxValue);
            int mappings = 0;
            var loader = new ModelLoader(null, null, stream => { mappings++; return new(stream); }, adapters: new(adapter));
            var descriptor = loader.Inspect(fixture);
            Assert(descriptor.Capability.Compute == SupportStatus.Supported && descriptor.EstimatedModelBytes > (ulong)long.MaxValue);
            Code(() => loader.Load(fixture), EngineError.BudgetExceeded);
            Assert(adapter.ValidationCalls == 2 && adapter.BuildCalls == 0 && mappings == 0 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
        });
        Case("math-public-surface-excludes-core-only-helpers", testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            foreach (string name in new[] { "Validate", "Distinct", "Strides", "RequireBroadcast" })
                Assert(!typeof(TensorTransformKernels).GetMethods().Any(method => method.Name == name));
            foreach (string name in new[] { "ElementCount", "RequireFinite", "FiniteResult" })
                Assert(!typeof(TensorOps).GetMethods().Any(method => method.Name == name));
            Assert(Type.GetType("Maomi.LLM.Runtime.Kernels.Scalar.NchwKernels, Maomi.LLM.Runtime") is null);
        });
        Case("validation-scope-expires-and-append-bound",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();var loader=new ModelLoader(adapters:new(a));_ =loader.Inspect(fixture);
            Code(()=>a.SavedDiagnostics!.Add(EngineError.InvalidModelSchema,"late",null,"late"),EngineError.Disposed);
            List<CapabilityIssue> issues=[new(EngineError.InvalidFormat,"prior",0,"format")];AdapterScope scope=new();var diagnostics=new ModelDiagnostics(issues,scope,1);
            diagnostics.Add(EngineError.InvalidModelSchema,"one",null,"one");Code(()=>diagnostics.Add(EngineError.InvalidModelSchema,"two",null,"two"),EngineError.LimitExceeded);Assert(issues.Count==2&&issues[0].ObjectName=="prior");
            scope.Active=false;Code(()=>_ =diagnostics.Count,EngineError.Disposed);
        });
        Case("foreign-bindings-rejected-shared-slots-allowed",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            using var stream=File.OpenRead(fixture);var foreign=GgufReader.Read(stream);var a=new Adapter(){Bindings=foreign.Tensors.ToArray()};var loader=new ModelLoader(adapters:new(a));Code(()=>loader.Load(fixture),EngineError.InvalidModelSchema);Assert(loader.Budget.ReservedBytes==0);
            var b=new Adapter(){ShareSlots=true};var valid=new ModelLoader(adapters:new(b));using var model=valid.Load(fixture);using var lease=model.AcquireSessionLease(b);Assert(lease.Profile.Tensors.Count==2&&ReferenceEquals(lease.Profile.Tensors[0],lease.Profile.Tensors[1]));
        });
        Case("mapping-failure-cleans-file-and-reservation",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();FileStream? stream=null;var loader=new ModelLoader(null,null,s=>{stream=s;throw new OutOfMemoryException("mapping injection");},adapters:new(a));Throws<OutOfMemoryException>(()=>loader.Load(fixture));Assert(stream!.SafeFileHandle.IsClosed&&loader.Budget.ReservedBytes==0);
        });
        Case("post-mapping-cancel-cleans-owner-and-stream",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter=new Adapter();using var ct=new CancellationTokenSource();WeightMapping? mapping=null;FileStream? stream=null;
            var loader=new ModelLoader(null,null,s=>{stream=s;mapping=new(s);ct.Cancel();return mapping;},adapters:new(adapter));
            Throws<OperationCanceledException>(()=>loader.Load(fixture,ct.Token));Assert(stream!.SafeFileHandle.IsClosed&&loader.Budget.ReservedBytes==0);
            Code(()=>mapping!.WithBytes(0,1,static(_,_)=>{},0),EngineError.Disposed);
        });
        Case("builder-failure-and-post-return-cancel-cleanup",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var fail=new Adapter(){FailBuild=true};var loader=new ModelLoader(adapters:new(fail));Throws<OutOfMemoryException>(()=>loader.Load(fixture));Assert(loader.Budget.ReservedBytes==0);
            using var ct=new CancellationTokenSource();var cancel=new Adapter(){CancelAfterBuild=true,Cancellation=ct};loader=new(adapters:new(cancel));Throws<OperationCanceledException>(()=>loader.Load(fixture,ct.Token));Assert(cancel.Product!.Disposals==1&&loader.Budget.ReservedBytes==0);
        });
        Case("arena-failure-cancel-and-once-only-admission",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();var loader=new ModelLoader(adapters:new(a));using var model=loader.Load(fixture);long resident=loader.Budget.ReservedBytes;
            using(var lease=model.AcquireSessionLease(a)) {Throws<OutOfMemoryException>(()=>lease.CreateWorkspace(128,64,default,_=>throw new OutOfMemoryException("arena injection")));}
            Assert(loader.Budget.ReservedBytes==resident&&loader.Budget.ActiveSessions==0);
            using(var lease=model.AcquireSessionLease(a)) {using var ct=new CancellationTokenSource();ct.Cancel();Throws<OperationCanceledException>(()=>lease.CreateWorkspace(128,64,ct.Token));}
            using(var lease=model.AcquireSessionLease(a)) { _=lease.CreateWorkspace(128);Throws<InvalidOperationException>(()=>lease.CreateWorkspace(128)); }
            Assert(loader.Budget.ReservedBytes==resident&&loader.Budget.ActiveSessions==0);
        });
        Case("constant-tensor-workspace-reentry-retains-all-products",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var a=new Adapter();var loader=new ModelLoader(adapters:new(a));var model=loader.Load(fixture);var lease=model.AcquireSessionLease(a);var arena=lease.CreateWorkspace(128);var session=new Session(lease);
            lease.WithConstants((constants,_)=>{
                session.Borrow(arena,()=>{model.Dispose();session.Dispose();Assert(!constants.Closed&&loader.Budget.ActiveSessions==1);});
                Assert(!constants.Closed&&model.MappingDisposeCount==0);lease.Dispose();Assert(!constants.Closed);
            },0);
            Assert(a.Product!.Disposals==1&&model.MappingDisposeCount==1&&loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0);model.Dispose();session.Dispose();
        });
        Case("base-session-dispose-waits-and-rejects-other-owner",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            var adapter=new Adapter();var loader=new ModelLoader(adapters:new(adapter));using var model=loader.Load(fixture);
            var lease=model.AcquireSessionLease(adapter);var arena=lease.CreateWorkspace(128);var session=new Session(lease);
            using(var other=model.AcquireSessionLease(adapter)) {var foreign=other.CreateWorkspace(128);Throws<ArgumentException>(()=>session.Borrow(foreign,()=>{}));}
            using ManualResetEventSlim entered=new(),release=new(),disposing=new();
            Task operation=Task.Run(()=>session.Borrow(arena,()=>{entered.Set();release.Wait();}));
            Assert(entered.Wait(TimeSpan.FromSeconds(10)));Task close=Task.Run(()=>{disposing.Set();session.Dispose();});Assert(disposing.Wait(TimeSpan.FromSeconds(10)));
            try {Assert(!close.IsCompleted);Assert(SpinWait.SpinUntil(()=>{try {session.Borrow(arena,()=>{});}catch(EngineException e) {if(e.Code==EngineError.Disposed)return true;if(e.Code==EngineError.SessionBusy)return false;}return false;},TimeSpan.FromSeconds(10)));} finally {release.Set();Task.WaitAll(operation,close);}
            Assert(loader.Budget.ActiveSessions==0);session.Dispose();
        });
        Case("context-tensor-ranges-and-expired-builder",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            using var stream=File.OpenRead(fixture);var doc=GgufReader.Read(stream);AdapterScope scope=new();List<CapabilityIssue> issues=[];ModelValidationContext context=new(doc,stream,new(issues,scope,1),scope);
            Span<byte> read=stackalloc byte[1];context.ReadTensorBytes(doc.Tensors[0],0,read);
            bool rejected=false;try{context.ReadTensorBytes(doc.Tensors[0],-1,read);}catch(ArgumentOutOfRangeException){rejected=true;}Assert(rejected);
            scope.Active=false;rejected=false;try{context.ReadTensorBytes(doc.Tensors[0],0,read);}catch(EngineException e) when(e.Code==EngineError.Disposed){rejected=true;}Assert(rejected);
            using var mapping=new WeightMapping(File.OpenRead(fixture));ModelLoadContext load=new(mapping,doc,new Profile(doc.Tensors),scope);rejected=false;try{load.WithTensorBytes(0,0,1,static(_,_)=>{},0);}catch(EngineException e) when(e.Code==EngineError.Disposed){rejected=true;}Assert(rejected);
        });
        Case("public-math-metadata-alias-chunks-and-tail",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            float[] storage=new float[2*65536+17];
            foreach(int index in new[]{0,65535,65536,storage.Length-1}) {int i=index;Throws<ArgumentException>(()=>TensorTransformKernels.Distinct(MemoryMarshal.Cast<float,int>(storage.AsSpan(i,1)),storage));}
            foreach(int index in new[]{65534,65536,storage.Length-2}) {int i=index;Throws<ArgumentException>(()=>TensorTransformKernels.Distinct(MemoryMarshal.Cast<float,long>(storage.AsSpan(i,2)),storage));}
            Throws<ArgumentException>(()=>TensorTransformKernels.Distinct(MemoryMarshal.Cast<float,long>(storage.AsSpan(0,storage.Length-1)),storage.AsSpan(131072,16)));
            TensorTransformKernels.Distinct(ReadOnlySpan<long>.Empty,storage);TensorTransformKernels.Distinct(new long[]{1,2},storage);TensorTransformKernels.Distinct(new int[]{1,2},Span<float>.Empty);
            long[] metadata=new long[65539];TensorTransformKernels.Distinct(metadata,storage);
        });
        Case("zero-active-shape-large-scratch-cancellation",testContext=>{
            string fixture=testContext.GetFixturePath("jev/maomi-jev-reference.gguf");
            float[] scratch=new float[2*65536+17];TransformerKernels.Attention([],[],[],[],[],scratch,1,0,0,1,0,false,1);
            using var ct=new CancellationTokenSource();ct.Cancel();Throws<OperationCanceledException>(()=>TransformerKernels.Attention([],[],[],[],[],scratch,1,0,0,1,0,false,1,ct.Token));
        });
        Case("profile-large-directory-reference-identity-and-shared-slots", _ => {
            foreach (int count in new[] { 0, 1, 32, 33, 1024 })
            {
                var tensors = Enumerable.Range(0, count).Select(i => new GgufTensorInfo($"w{i}", [8], 0, (ulong)i * 32, 8, 32, 0)).ToArray();
                var document = new GgufDocument([], tensors, [], 0, (ulong)count * 32, 32, 0);
                var reversed = new Profile(Enumerable.Reverse(tensors));
                reversed.Verify(document, count);
                if (count == 0) continue;
                new Profile(Enumerable.Repeat(tensors[^1], count)).Verify(document, count);
                var foreign = new GgufTensorInfo(tensors[^1].Name, [8], 0, tensors[^1].RelativeOffset, 8, 32, 0);
                Code(() => new Profile([foreign]).Verify(document, count), EngineError.InvalidModelSchema);
                Code(() => new Profile([null!]).Verify(document, count), EngineError.InvalidModelSchema);
                Assert(ReferenceEquals(reversed.Tensors[0], tensors[^1]));
            }
        });
        return tests;
    }
}




