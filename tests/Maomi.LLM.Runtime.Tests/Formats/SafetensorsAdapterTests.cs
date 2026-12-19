using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class SafetensorsAdapterTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("explicit-source-adapter-and-original-mapped-bytes", DirectLoad),
        new("config-errors-and-source-metadata-cannot-spoof-dispatch", Config),
        new("companion-path-size-cumulative-budget-and-cancellation", Companion),
        new("pinned-companion-rechecked-after-admission", PinnedCompanion),
        new("cached-model-integrity-rejects-another-pin", CachedModelIntegrity),
        new("source-mapping-failure-and-budget-rollback", Rollback),
        new("shards-and-limits-are-explicit", Shards),
    ];
    private static string Create(TestContext context, out TemporaryDirectory temp)
    {
        temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "weights.bin");
        byte[] wire = SafetensorsTests.Wire("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"__metadata__\":{\"general.architecture\":\"spoofed\",\"maomi.profile\":\"spoofed\"}}",4);
        wire[^4] = 7;
        File.WriteAllBytes(path, wire);
        File.WriteAllText(Path.Combine(temp.DirectoryPath,"config.json"), "{\"model_type\":\"synthetic\"}");
        File.WriteAllBytes(Path.Combine(temp.DirectoryPath,"vocab.txt"), [1,2,3,4]);
        return path;
    }
    private static void DirectLoad(TestContext context)
    {
        string path = Create(context,out var temp); using (temp)
        {
            SyntheticAdapter adapter = new(); ModelLoader loader = new(adapters:new(adapter));
            using (var model = loader.Load(path))
            using (var lease = model.AcquireSessionLease(adapter))
            {
                AssertEx.Equal(ModelFileFormat.Safetensors,model.Descriptor.FileFormat);
                AssertEx.Equal("synthetic",model.Descriptor.Architecture);
                AssertEx.Equal("synthetic-native",model.Descriptor.Profile);
                lease.WithTensorBytes(0,0,4,static (bytes,_) => AssertEx.True(bytes.SequenceEqual(new byte[] {7,0,0,0})),0);
                AssertEx.Equal(1,adapter.Builds);
                AssertEx.Throws<IOException>(() => File.Open(path,FileMode.Open,FileAccess.Write,FileShare.ReadWrite));
            }
            AssertEx.Equal(0L,loader.Budget.ReservedBytes);
            AssertEx.Equal(1,adapter.Disposals);
            AssertEx.Throws<ArgumentException>(() => new ModelAdapterRegistry(adapter,new SyntheticAdapter("other")));
        }
    }
    private static void Config(TestContext context)
    {
        string path = Create(context,out var temp); using (temp)
        {
            var loader = new ModelLoader(adapters:new(new SyntheticAdapter()));
            string config = Path.Combine(temp.DirectoryPath,"config.json");
            foreach (string json in new[] { "[]", "{\"model_type\":1}", "{\"model_type\":\"synthetic\",\"model_type\":\"other\"}", "{" })
            {
                File.WriteAllText(config,json);
                var d = loader.Inspect(path);
                AssertEx.Equal(FormatStatus.Valid,d.Capability.Format);
                AssertEx.True(d.Capability.Issues.Any(i=>i.Code==EngineError.InvalidModelSchema));
                AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,EngineError.InvalidModelSchema);
                AssertEx.Equal(0L,loader.Budget.ReservedBytes);
            }
            foreach (string json in new[] { "{}", "{\"model_type\":\"other\"}" })
            {
                File.WriteAllText(config,json);
                AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,EngineError.UnsupportedArchitecture);
            }
            File.Delete(config);
            AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,EngineError.UnsupportedArchitecture);
        }
    }
    private static void Companion(TestContext context)
    {
        string path = Create(context,out var temp); using (temp)
        {
            foreach (int mode in new[] {1,2,3})
            {
                var adapter = new SyntheticAdapter(mode:mode);
                ModelLoader loader = new(adapters:new(adapter));
                if(mode==1) AssertEx.Throws<ArgumentException>(()=>loader.Load(path));
                else AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,mode==2?EngineError.LimitExceeded:EngineError.BudgetExceeded);
                AssertEx.Equal(0L,loader.Budget.ReservedBytes); AssertEx.Equal(0,adapter.Builds);
            }
            using CancellationTokenSource cts = new(); cts.Cancel();
            ModelLoader cancelled = new(adapters:new(new SyntheticAdapter()));
            AssertEx.Throws<OperationCanceledException>(()=>cancelled.Load(path,cts.Token));
            AssertEx.Equal(0L,cancelled.Budget.ReservedBytes);
        }
    }
    private static void PinnedCompanion(TestContext context)
    {
        string path = Create(context, out var temp);
        using (temp)
        {
            string vocab = Path.Combine(temp.DirectoryPath, "vocab.txt");
            var adapter = new SyntheticAdapter(mode: 4);
            var loader = new ModelLoader(adapters: new(adapter));
            using (loader.Load(path)) { }
            AssertEx.Equal(1, adapter.Builds);
            adapter.AfterCheck = () => File.WriteAllBytes(vocab, [1, 2, 3, 5]);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(path), e => e.Code, EngineError.InvalidModelSchema);
            AssertEx.Equal(2, adapter.Builds);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(path), e => e.Code, EngineError.InvalidModelSchema);
            AssertEx.Equal(2, adapter.Builds);
            File.Delete(vocab);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(path), e => e.Code, EngineError.IoError);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        }
    }

    private static void CachedModelIntegrity(TestContext context)
    {
        string path = Create(context, out var temp);
        using (temp)
        {
            string digest = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(path)));
            var adapter = new SyntheticAdapter(mode: 5, fileDigest: new string('0', 64));
            var loader = new ModelLoader(new() { ExpectedModelSha256 = digest }, adapters: new(adapter));
            var error = AssertEx.Throws<EngineException>(() => loader.Load(path));
            AssertEx.Equal(EngineError.InvalidModelSchema, error.Code);
            AssertEx.Equal("integrity.sha256", error.ObjectName);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        }
    }
    private static void Rollback(TestContext context)
    {
        string path = Create(context,out var temp); using (temp)
        {
            SyntheticAdapter adapter = new();
            FileStream? handle = null;
            ModelLoader loader = new(null,null,stream => {handle=stream;throw new IOException("injected");},adapters:new(adapter));
            AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,EngineError.IoError);
            AssertEx.True(handle!.SafeFileHandle.IsClosed);
            AssertEx.Equal(0L,loader.Budget.ReservedBytes); AssertEx.Equal(0,adapter.Builds);
            ModelLoader tiny = new(new(){MaxControlledBytes=1024},adapters:new(adapter));
            AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>tiny.Load(path),e=>e.Code,EngineError.BudgetExceeded);
            AssertEx.Equal(0L,tiny.Budget.ReservedBytes);
        }
    }
    private static void Shards(TestContext context)
    {
        using var temp = context.CreateTemporaryDirectory();
        string index = Path.Combine(temp.DirectoryPath,"model.safetensors.index.json"); File.WriteAllText(index,"{}");
        ModelLoader loader = new();
        foreach(string path in new[]{index,temp.DirectoryPath})
        {
            AssertEx.ThrowsWithCode<EngineException,EngineError>(()=>loader.Load(path),e=>e.Code,EngineError.UnsupportedSplitModel);
            AssertEx.Equal(0L,loader.Budget.ReservedBytes);
        }
        foreach(var limits in new Maomi.LLM.Runtime.Formats.Safetensors.SafetensorsReadLimits[] {new(){MaxHeaderBytes=0},new(){MaxRank=0},new(){MaxTensorCount=-1},new(){MaxConfigBytes=0}})
            AssertEx.Throws<ArgumentOutOfRangeException>(()=>new ModelLoader(new(){SafetensorsReadLimits=limits}));
    }

    private sealed class SyntheticProfile(IEnumerable<GgufTensorInfo> tensors, ulong bytes = 0):ValidatedModelProfile(tensors,bytes,0)
    { public override string? ProfileName => "synthetic-native"; }
    private sealed class Constants(Action dispose):LoadedModelConstants
    { public override void Dispose()=>dispose(); }
    private sealed class SyntheticAdapter(string architecture="synthetic",int mode=0,string? fileDigest=null):ModelAdapter<SyntheticProfile,Constants>(architecture,mode == 4 ? 131072 : 2048,16)
    {
        public override string? SafetensorsModelType=>"synthetic";
        internal int Builds,Disposals;
        internal Action? AfterCheck;
        private static readonly ModelCompanion Vocab = new("vocab.txt", 4,
            Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(new byte[] { 1, 2, 3, 4 })));
        protected override SyntheticProfile? Validate(ModelValidationContext context,CancellationToken ct)
        {
            if (mode == 5) context.VerifyFileSha256(fileDigest!, ct);
            if (mode == 4)
            {
                context.VerifyCompanion(Vocab, ct);
                AfterCheck?.Invoke();
                return new(context.Document.Tensors, 2048);
            }
            if(mode==1) context.ReadCompanionFile("../vocab.txt",4,ct);
            else if(mode==2) context.ReadCompanionFile("vocab.txt",3,ct);
            else
            {
                var bytes=context.ReadCompanionFile("vocab.txt",4,ct);
                AssertEx.True(bytes.Span.SequenceEqual(new byte[]{1,2,3,4}));
                if(mode==3) context.ReadCompanionFile("vocab.txt",4,ct);
            }
            return new(context.Document.Tensors);
        }
        protected override Constants BuildConstants(SyntheticProfile profile,ModelLoadContext context,CancellationToken ct)
        {
            Builds++;
            if (mode == 4) AssertEx.True(context.ReadCompanion(Vocab, ct).AsSpan().SequenceEqual(new byte[] { 1, 2, 3, 4 }));
            return new(()=>Disposals++);
        }
    }
}
