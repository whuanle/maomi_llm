using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Tests.Formats;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class ProfileAdapterTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("shuffled-jev-schema-bindings-and-compatibility", Shuffled),
        new("unimplemented-real-adapters-never-admit", Unsupported),
        new("wrong-kind-rejected-before-slot", WrongKind),
        new("load-constants-after-resize-cleanup", Constants),
        new("constructed-constants-cancel-and-lease-lifetime", ConstructedConstants),
    ];

    private static void Shuffled(TestContext context)
    {
        JevTestBytes wire = new(); wire.Tensors.Reverse();
        var fixture = wire.Build();
        using TemporaryDirectory temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "shuffled.gguf"); File.WriteAllBytes(path, fixture.Bytes);
        ModelLoader loader = ModuleComposition.CreateLoader();
        ModelDescriptor inspected = loader.Inspect(path);
        AssertEx.True(inspected.GetJevProfile() is not null);
        AssertEx.True(inspected.ValidatedProfile is JevValidatedModelProfile);
        AssertEx.Equal(320UL, inspected.EstimatedConstantBytes);
        AssertEx.Equal(2048UL, inspected.EstimatedSessionWorkspaceBytes);
        using LoadedModel model = loader.Load(path);
        using ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        string[] names = ["jev.emb", "jev.w1", "jev.b1", "jev.w2", "jev.b2", "jev.sigmoid_lut"];
        AssertEx.Equal("jev.sigmoid_lut", model.Descriptor.Tensors[0].Name);
        for (int slot = 0; slot < names.Length; slot++)
        {
            var tensor = model.Descriptor.ValidatedProfile!.Tensors[slot];
            AssertEx.Equal(names[slot], tensor.Name);
            AssertEx.True(ReferenceEquals(tensor, model.GetJevProfile().Tensors[slot]));
            int start = checked((int)(model.Descriptor.Document!.DataOffset + tensor.RelativeOffset));
            int length = checked((int)tensor.ByteLength!.Value);
            lease.WithTensorBytes(slot, 0, length, static (bytes, expected) => AssertEx.True(bytes.SequenceEqual(expected)), fixture.Bytes.AsSpan(start, length));
        }
        AssertEx.Throws<NotSupportedException>(() => ((IList<GgufTensorInfo>)model.Descriptor.ValidatedProfile!.Tensors).Clear());
    }

    private static void Unsupported(TestContext context)
    {
        using TemporaryDirectory temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "unsupported.gguf");
        foreach (var adapter in new[] {
            (Architecture: "maomibert", Profile: "maomi.minilm-l6-v2.f32.v1"),
            (Architecture: "maomippocrv4", Profile: "maomi.ppocrv4.rec.f32.v1"),
            (Architecture: "maomippocrv4", Profile: "maomi.ppocrv4.det320.f32.v1"),
            (Architecture: "maomimarian", Profile: "maomi-marian"),
            (Architecture: "future", Profile: "unknown") })
        foreach (int corruption in new[] { 0, 1, 2, 3, 4 })
        {
            string architecture = adapter.Architecture;
            JevTestBytes wire = new(); wire.Set(JevTestBytes.Text("general.architecture", architecture));
            wire.Set(JevTestBytes.Text("maomi.profile", adapter.Profile));
            if (architecture is "maomibert" or "maomippocrv4") wire.Metadata.RemoveAll(m => m.Name == "maomi.schema_version");
            if (architecture == "maomimarian") wire.Set(JevTestBytes.Number("maomi.marian.profile_version", 1));
            if (corruption == 1) wire.Set(JevTestBytes.Number("maomi.profile", 42));
            if (corruption == 2) wire.Metadata.RemoveAll(m => m.Name == "maomi.profile");
            if (corruption == 3) wire.Set(JevTestBytes.Number("maomi.schema_version", 999));
            if (corruption == 4) wire.Set(JevTestBytes.Text("maomi.profile", "unknown-exact-profile"));
            File.WriteAllBytes(path, wire.Build().Bytes);
            ModelLoader loader = ModuleComposition.CreateLoader(); ModelDescriptor descriptor = loader.Inspect(path);
            bool recognized = architecture != "future";
            AssertEx.Equal(recognized ? SupportStatus.Supported : SupportStatus.Unsupported, descriptor.Capability.Architecture);
            AssertEx.Equal(recognized ? SupportStatus.Unsupported : SupportStatus.NotEvaluated, descriptor.Capability.Compute);
            EngineError code = !recognized ? EngineError.UnsupportedArchitecture : (architecture == "maomibert" && corruption is 0 or 1 or 2 || architecture == "maomippocrv4" && adapter.Profile == "maomi.ppocrv4.rec.f32.v1" && corruption == 0) ? EngineError.InvalidModelSchema : EngineError.UnsupportedProfile;
            AssertEx.True(descriptor.Capability.Issues.Any(i => i.Code == code),$"{architecture}/{adapter.Profile}/{corruption}: {string.Join(';',descriptor.Capability.Issues)}");
            AssertEx.True(descriptor.GetJevProfile() is null && descriptor.ValidatedProfile is null);
            AssertEx.Equal(0UL, descriptor.EstimatedConstantBytes);
            AssertEx.True(descriptor.EstimatedSessionWorkspaceBytes is null);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(path), e => e.Code, code);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
    }

    private static void WrongKind(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        using LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        foreach (Action wrong in new Action[] { () => model.CreateMiniLmEmbeddingSession(), () => model.CreatePpOcrV4RecSession(), () => model.AcquireSessionLease(new PpOcrV4Adapter()), () => model.AcquireSessionLease(new JevAdapter()) })
        {
            AssertEx.ThrowsWithCode<EngineException, EngineError>(wrong, e => e.Code, EngineError.UnsupportedProfile);
            AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(model.ControlledBytes, loader.Budget.ReservedBytes);
        }
    }

    private static void Constants(TestContext context)
    {
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        foreach (bool cancel in new[] { false, true })
        {
            using CancellationTokenSource cancellation = new();
            WeightMapping? mapping = null; FileStream? handle = null; bool entered = false;
            ModelLoader? loader = null;
            loader = ModuleComposition.CreateLoader(null, null, stream => { handle = stream; return mapping = new(stream); }, (profile, weights, ct) =>
            {
                entered = true;
                AssertEx.True(profile is JevValidatedModelProfile);
                AssertEx.True(loader!.Budget.ReservedBytes < loader.ParseReservationBytes);
                weights.WithBytes(0, 4, static (bytes, _) => AssertEx.True(bytes.SequenceEqual("GGUF"u8)), 0);
                if (cancel) { cancellation.Cancel(); ct.ThrowIfCancellationRequested(); }
                throw new OutOfMemoryException("injected constant construction failure");
            });
            AssertEx.True(loader.Inspect(path).GetJevProfile() is not null); AssertEx.True(!entered);
            if (cancel) AssertEx.Throws<OperationCanceledException>(() => loader.Load(path, cancellation.Token));
            else AssertEx.Throws<OutOfMemoryException>(() => loader.Load(path));
            AssertEx.True(entered && handle!.SafeFileHandle.IsClosed);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => mapping!.WithBytes(0, 1, static (_, _) => { }, 0), e => e.Code, EngineError.Disposed);
        }
    }

    private static void ConstructedConstants(TestContext context)
    {
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        using CancellationTokenSource cancellation = new();
        TrackingConstants cancelledConstants = new();
        ModelLoader cancelled = ModuleComposition.CreateLoader(null, null, static stream => new(stream), (_, _, _) => { cancellation.Cancel(); return cancelledConstants; });
        AssertEx.Throws<OperationCanceledException>(() => cancelled.Load(path, cancellation.Token));
        AssertEx.Equal(1, cancelledConstants.DisposeCount); AssertEx.Equal(0L, cancelled.Budget.ReservedBytes);
        TrackingConstants retainedConstants = new();
        TrackingAdapter adapter=new(retainedConstants);
        ModelLoader loader = new(adapters:new(adapter));
        LoadedModel model = loader.Load(path); ModelLease lease = model.AcquireSessionLease(adapter);
        model.Dispose(); AssertEx.Equal(0, retainedConstants.DisposeCount);
        lease.WithTensorBytes(0, 0, 1, static (bytes, state) =>
        {
            state.Lease.Dispose(); AssertEx.Equal(0, state.Constants.DisposeCount); AssertEx.Equal(1, bytes.Length);
        }, (Lease: lease, Constants: retainedConstants));
        AssertEx.Equal(1, retainedConstants.DisposeCount); AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        model.Dispose(); lease.Dispose(); AssertEx.Equal(1, retainedConstants.DisposeCount);
    }

    private sealed class TrackingAdapter(TrackingConstants constants) : ModelAdapter<JevValidatedModelProfile,TrackingConstants>("maomijev",JevRuntime.Adapter.ValidationAllowanceBytes,512) {
        protected override JevValidatedModelProfile? Validate(ModelValidationContext context,CancellationToken ct) => (JevValidatedModelProfile?)JevRuntime.Instance.ValidateCore(context,ct);
        protected override TrackingConstants BuildConstants(JevValidatedModelProfile profile,ModelLoadContext context,CancellationToken ct)=>constants;
    }
    private sealed class TrackingConstants : LoadedModelConstants
    {
        internal int DisposeCount { get; private set; }
        public override void Dispose() => DisposeCount++;
    }
}

