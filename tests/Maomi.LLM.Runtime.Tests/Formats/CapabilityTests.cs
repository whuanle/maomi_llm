using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class CapabilityTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("unknown-architecture", UnknownArchitecture),
        new("valid-jev-and-estimates", ValidJev),
        new("exported-reference-static-inspect", ExportedReference),
        new("each-required-tensor-missing", MissingTensors),
        new("each-tensor-shape-and-type", TensorSchema),
        new("extra-tensor", ExtraTensor),
        new("each-required-metadata-missing-and-type", MetadataSchema),
        new("metadata-ranges-and-boundaries", Ranges),
        new("lut-full-i32-values", Lut),
        new("unknown-profile-and-schema", UnknownProfile),
        new("quantized-layout-and-version-matrix", Quantization),
        new("unknown-layout-partial", Partial),
        new("all-schema-issues-retained", CompleteIssues),
        new("format-damage-versus-unsupported-container", Containers),
        new("directory-and-small-constant-only", BoundedReads),
        new("io-and-cancellation", IoAndCancellation),
        new("non-readable-or-non-seekable-model-input", NonFileInput),
        new("immutable-validated-profile-and-report", Immutable),
        new("engine-options-and-budget-enforcement", Options),
    ];

    private static void UnknownArchitecture(TestContext context)
    {
        ModelDescriptor descriptor = ModuleComposition.CreateLoader().Inspect(context.GetFixturePath("gguf/manual-i8.gguf"));
        AssertEx.Equal(FormatStatus.Valid, descriptor.Capability.Format);
        AssertEx.Equal(SupportStatus.Unsupported, descriptor.Capability.Architecture);
        AssertEx.Equal(SupportStatus.NotEvaluated, descriptor.Capability.Compute);
        AssertIssue(descriptor, EngineError.UnsupportedArchitecture, "general.architecture");
        AssertEx.Equal(3U, descriptor.FileVersion);
        AssertEx.Equal(4UL, descriptor.WeightBytes);
        AssertEx.True(descriptor.GetJevProfile() is null && descriptor.EstimatedSessionWorkspaceBytes is null);
        AssertEx.Equal(SupportStatus.Supported, descriptor.Capability.Tensors[0].StorageLayout);
        AssertEx.Equal(SupportStatus.NotEvaluated, descriptor.Capability.Tensors[0].Compute);
    }

    private static ModelDescriptor Inspect(byte[] bytes) { using MemoryStream stream = new(bytes, false); return ModuleComposition.CreateLoader().Inspect(stream); }
    private static ModelDescriptor Inspect(JevTestBytes bytes) => Inspect(bytes.Build().Bytes);
    private static void AssertIssue(ModelDescriptor model, EngineError code, string name) =>
        AssertEx.True(model.Capability.Issues.Any(i => i.Code == code && i.ObjectName == name), $"Missing {code}/{name}");
    private static void InvalidSchema(ModelDescriptor model, string name)
    {
        AssertEx.Equal(FormatStatus.Valid, model.Capability.Format);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
        AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Compute);
        AssertIssue(model, EngineError.InvalidModelSchema, name);
        AssertEx.True(model.GetJevProfile() is null);
        AssertEx.True(model.Capability.Issues.All(i => i.Code != EngineError.InvalidFormat));
    }

    private static void ValidJev(TestContext context)
    {
        JevTestBytes fixture = new();
        var wire = fixture.Build();
        using TemporaryDirectory temporary = context.CreateTemporaryDirectory();
        string path = Path.Combine(temporary.DirectoryPath, "jev.gguf");
        File.WriteAllBytes(path, wire.Bytes);
        ModelDescriptor model = ModuleComposition.CreateLoader().Inspect(path);
        AssertEx.Equal(FormatStatus.Valid, model.Capability.Format);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Compute);
        AssertEx.Equal(0, model.Capability.Issues.Count);
        AssertEx.Equal("maomijev", model.Architecture);
        AssertEx.Equal("jev.int8-recurrent.v1", model.Profile);
        AssertEx.Equal("synthetic JEV", model.Name);
        AssertEx.Equal(1U, model.SchemaVersion);
        AssertEx.Equal(22032UL, model.WeightBytes);
        AssertEx.Equal(6, model.Tensors.Count);
        AssertEx.Equal((ulong)wire.Bytes.Length, model.FileBytes);
        AssertEx.True(model.EstimatedMetadataBytes >= model.Document!.AccountedMetadataBytes);
        AssertEx.True(model.EstimatedConstantBytes >= 256);
        AssertEx.Equal(model.WeightBytes + model.EstimatedMetadataBytes + model.EstimatedConstantBytes, model.EstimatedModelBytes);
        AssertEx.Equal(2048UL, model.EstimatedSessionWorkspaceBytes);
        ValidatedJevProfile profile = model.GetJevProfile()!;
        AssertEx.Equal("test-revision", profile.ReferenceRevision);
        AssertEx.Equal(73U, profile.ModelGeneration);
        AssertEx.Equal(3U, profile.Shift1); AssertEx.Equal(4U, profile.Shift2); AssertEx.Equal(5U, profile.EmbeddingShift);
        AssertEx.Equal(201U, profile.ThresholdDeny); AssertEx.Equal(17U, profile.MaxUncertainty);
        AssertEx.Equal(256, profile.SigmoidLut.Count);
        for (int i = 0; i < 256; i++) AssertEx.Equal((byte)(255 - i), profile.SigmoidLut[i]);
        AssertEx.True(model.Capability.Tensors.All(t => t.StorageLayout == SupportStatus.Supported && t.Compute == SupportStatus.Supported));
    }

    private static void ExportedReference(TestContext context)
    {
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        byte[] raw = File.ReadAllBytes(context.GetFixturePath("jev/ebpf_jev_model.bin"));
        byte[] exported = File.ReadAllBytes(path);
        AssertEx.Equal(21280, raw.Length);
        AssertEx.Equal("AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313",
            Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(raw)));
        AssertEx.Equal(22880, exported.Length);
        AssertEx.Equal("E210C711507AAC710B1D6D0E8D64F33E232E3E16308AA8C23C664EBC6DBD5E63",
            Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(exported)));
        // Static format/schema inspection only. No kernel, Load or parity execution.
        ModelDescriptor model = ModuleComposition.CreateLoader(new EngineOptions()).Inspect(path);
        AssertEx.Equal(FormatStatus.Valid, model.Capability.Format);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Compute);
        AssertEx.Equal(0, model.Capability.Issues.Count);
        AssertEx.Equal(22032UL, model.WeightBytes);
        AssertEx.Equal(22880UL, model.FileBytes);
        AssertEx.Equal("maomi-jev-reference", model.Name);
        AssertEx.Equal("jev.int8-recurrent.v1", model.Profile);
        AssertEx.Equal(1U, model.SchemaVersion);
        AssertEx.Equal(832UL, model.Document!.DataOffset);
        AssertEx.Equal(32U, model.Document.Alignment);
        AssertEx.Equal(6, model.Tensors.Count);
        ValidatedJevProfile profile = model.GetJevProfile()!;
        AssertEx.Equal("llm.asm:31ec3af03ce17c3179488357e24adcf0b3db738e", profile.ReferenceRevision);
        AssertEx.Equal(System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(4, 4)), profile.ModelGeneration);
        AssertEx.Equal((uint)raw[8], profile.Shift1);
        AssertEx.Equal((uint)raw[9], profile.Shift2);
        AssertEx.Equal((uint)raw[12], profile.EmbeddingShift);
        AssertEx.Equal((uint)raw[10], profile.ThresholdDeny);
        AssertEx.Equal((uint)raw[11], profile.MaxUncertainty);
        for (int i = 0; i < 256; i++) AssertEx.Equal(raw[21024 + i], profile.SigmoidLut[i]);
        AssertEx.True(model.Capability.Tensors.All(t => t.StorageLayout == SupportStatus.Supported && t.Compute == SupportStatus.Supported));
    }

    private static void MissingTensors(TestContext context)
    {
        foreach (string name in new JevTestBytes().Tensors.Select(t => t.Name))
        {
            JevTestBytes fixture = new(); fixture.Tensors.RemoveAll(t => t.Name == name);
            InvalidSchema(Inspect(fixture), name);
        }
    }

    private static void TensorSchema(TestContext context)
    {
        for (int i = 0; i < 6; i++)
        {
            JevTestBytes shape = new();
            string name = shape.Tensors[i].Name;
            shape.Tensors[i] = shape.Tensors[i] with { Dimensions = [32] };
            InvalidSchema(Inspect(shape), name);
            JevTestBytes type = new(); type.Tensors[i] = type.Tensors[i] with { Type = 0 };
            InvalidSchema(Inspect(type), name);
        }
        JevTestBytes reversed = new(); reversed.Tensors[0] = reversed.Tensors[0] with { Dimensions = [1024, 16] };
        InvalidSchema(Inspect(reversed), "jev.emb");
    }

    private static void ExtraTensor(TestContext context)
    {
        JevTestBytes fixture = new(); fixture.Tensors.Add(new("extra", [4], 24, 0));
        InvalidSchema(Inspect(fixture), "extra");
    }

    private static void MetadataSchema(TestContext context)
    {
        foreach (string key in new JevTestBytes().Metadata.Select(m => m.Name).Where(k => k != "general.name"))
        {
            JevTestBytes missing = new(); missing.Metadata.RemoveAll(m => m.Name == key);
            ModelDescriptor absent = Inspect(missing);
            if (key == "general.architecture")
            {
                AssertEx.Equal(FormatStatus.Valid, absent.Capability.Format);
                AssertEx.Equal(SupportStatus.NotEvaluated, absent.Capability.Architecture);
                AssertEx.Equal(SupportStatus.NotEvaluated, absent.Capability.Compute);
                AssertIssue(absent, EngineError.InvalidModelSchema, key);
            }
            else InvalidSchema(absent, key);
            JevTestBytes wrong = new(); wrong.Set(new(key, 7, w => w.Write((byte)1)));
            ModelDescriptor invalid = Inspect(wrong);
            if (key == "general.architecture")
            {
                AssertEx.Equal(FormatStatus.Invalid, invalid.Capability.Format); // GGUF规范层的strict字段。
                AssertIssue(invalid, EngineError.InvalidFormat, key);
            }
            else InvalidSchema(invalid, key);
        }
        foreach (string key in new[] { "maomi.profile", "maomi.reference_revision" })
        {
            JevTestBytes fixture = new(); fixture.Set(JevTestBytes.Text(key, ""));
            InvalidSchema(Inspect(fixture), key);
        }
        JevTestBytes noName = new(); noName.Metadata.RemoveAll(m => m.Name == "general.name");
        AssertEx.Equal(SupportStatus.Supported, Inspect(noName).Capability.Compute);
    }

    private static void Ranges(TestContext context)
    {
        foreach (string key in new[] { "maomi.jev.shift1", "maomi.jev.shift2", "maomi.jev.emb_shift", "maomi.jev.thresh_deny", "maomi.jev.max_uncertainty" })
        {
            uint maximum = key.Contains("shift", StringComparison.Ordinal) ? 30U : 255U;
            foreach (uint value in new[] { 0U, maximum })
            {
                JevTestBytes fixture = new(); fixture.Set(JevTestBytes.Number(key, value));
                AssertEx.Equal(SupportStatus.Supported, Inspect(fixture).Capability.Compute);
            }
            foreach (uint value in new[] { maximum + 1, uint.MaxValue })
            {
                JevTestBytes fixture = new(); fixture.Set(JevTestBytes.Number(key, value));
                InvalidSchema(Inspect(fixture), key);
            }
            JevTestBytes negative = new(); negative.Set(new(key, 5, w => w.Write(-1)));
            InvalidSchema(Inspect(negative), key);
        }
        JevTestBytes generation = new(); generation.Set(JevTestBytes.Number("maomi.jev.model_gen", uint.MaxValue));
        AssertEx.Equal(uint.MaxValue, Inspect(generation).GetJevProfile()!.ModelGeneration);
    }

    private static void Lut(TestContext context)
    {
        foreach (int value in new[] { -1, 256, int.MinValue, int.MaxValue })
        {
            var wire = new JevTestBytes().Build(231, value);
            ModelDescriptor model = Inspect(wire.Bytes);
            InvalidSchema(model, "jev.sigmoid_lut");
            AssertEx.Equal((ulong)(wire.LutOffset + 231 * 4), model.Capability.Issues.Single(i => i.Code == EngineError.InvalidModelSchema).Offset);
        }
    }

    private static void UnknownProfile(TestContext context)
    {
        foreach (GgufTestBytes.Metadata entry in new[] { JevTestBytes.Text("maomi.profile", "jev.future.v2"),
            JevTestBytes.Number("maomi.schema_version", 2), JevTestBytes.Number("maomi.schema_version", 0) })
        {
            JevTestBytes fixture = new(); fixture.Set(entry);
            // Future schemas may use entirely different tensors and metadata.
            fixture.Tensors.Clear(); fixture.Metadata.RemoveAll(m => m.Name.StartsWith("maomi.jev.", StringComparison.Ordinal) || m.Name == "maomi.reference_revision");
            ModelDescriptor model = Inspect(fixture);
            AssertEx.Equal(FormatStatus.Valid, model.Capability.Format);
            AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
            AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Compute);
            AssertEx.Equal(1, model.Capability.Issues.Count);
            AssertIssue(model, EngineError.UnsupportedProfile, entry.Name);
        }
    }

    private static void Quantization(TestContext context)
    {
        foreach ((uint type, ulong elements, int bytes) in new (uint, ulong, int)[]
                 { (2, 32, 18), (6, 32, 22), (8, 32, 34), (11, 256, 110), (13, 256, 176) })
        foreach (uint? version in new uint?[] { null, 0, 1, 2, uint.MaxValue })
        {
            List<GgufTestBytes.Metadata> metadata = [JevTestBytes.Text("general.architecture", "future")];
            if (version.HasValue) metadata.Add(JevTestBytes.Number("general.quantization_version", version.Value));
            ModelDescriptor model = Inspect(GgufTestBytes.Build(metadata.ToArray(), [new("q", [elements], type, 0)], payloadBytes: bytes));
            AssertEx.Equal(FormatStatus.Valid, model.Capability.Format);
            AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Architecture);
            AssertEx.Equal(SupportStatus.NotEvaluated, model.Capability.Compute);
            AssertEx.Equal(SupportStatus.Supported, model.Capability.Tensors[0].StorageLayout);
            AssertEx.Equal(version == 2 && type is 2 or 8 ? SupportStatus.Supported : SupportStatus.Unsupported,
                model.Capability.Tensors[0].Compute);
            if (version != 2) AssertIssue(model, EngineError.UnsupportedQuantizationVersion, "general.quantization_version");
            else AssertEx.True(!model.Capability.Issues.Any(i => i.Code == EngineError.UnsupportedQuantizationVersion));
            AssertEx.Equal((ulong)bytes, model.WeightBytes);
        }
        JevTestBytes jev = new(); jev.Tensors[1] = jev.Tensors[1] with { Type = 8 };
        ModelDescriptor mismatch = Inspect(jev);
        InvalidSchema(mismatch, "jev.w1");
        AssertIssue(mismatch, EngineError.UnsupportedQuantizationVersion, "general.quantization_version");
    }

    private static void Partial(TestContext context)
    {
        JevTestBytes fixture = new(); fixture.Tensors.Add(new("unknown", [32], uint.MaxValue, 0));
        ModelDescriptor model = Inspect(fixture);
        AssertEx.Equal(FormatStatus.Partial, model.Capability.Format);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
        AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Compute);
        AssertIssue(model, EngineError.UnsupportedTensorType, "unknown");
        AssertIssue(model, EngineError.InvalidModelSchema, "unknown");
        AssertEx.Equal(22032UL, model.KnownWeightBytes);
        AssertEx.True(model.WeightBytes is null && model.EstimatedModelBytes is null);
        AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Tensors.Single(t => t.Tensor.Name == "unknown").StorageLayout);
    }

    private static void CompleteIssues(TestContext context)
    {
        JevTestBytes fixture = new();
        fixture.Metadata.RemoveAll(m => m.Name == "maomi.reference_revision" || m.Name.StartsWith("maomi.jev.", StringComparison.Ordinal));
        fixture.Tensors.RemoveAll(t => t.Name != "jev.sigmoid_lut");
        fixture.Tensors.Add(new("extra", [4], 24, 0));
        ModelDescriptor model = Inspect(fixture.Build(0, -1).Bytes);
        InvalidSchema(model, "maomi.reference_revision");
        AssertEx.Equal(14, model.Capability.Issues.Count); // 7 metadata + 5 missing tensors + extra + bad LUT.
        AssertEx.True(model.Capability.Issues.All(i => i.Code == EngineError.InvalidModelSchema && i.ObjectName.Length != 0));
        JevTestBytes another = new(); var wire = another.Build(0, -1);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(wire.Bytes.AsSpan(wire.LutOffset + 255 * 4), 256);
        AssertEx.Equal(2, Inspect(wire.Bytes).Capability.Issues.Count);
    }

    private static void Containers(TestContext context)
    {
        foreach ((string file, FormatStatus status, EngineError error) in new[]
        {
            ("wrong-magic.gguf", FormatStatus.Invalid, EngineError.InvalidFormat),
            ("truncated-data.gguf", FormatStatus.Invalid, EngineError.TruncatedFile),
            ("version-two.gguf", FormatStatus.Partial, EngineError.UnsupportedVersion),
            ("big-endian.gguf", FormatStatus.Partial, EngineError.UnsupportedEndian),
            ("split-model.gguf", FormatStatus.Partial, EngineError.UnsupportedSplitModel),
        })
        {
            ModelDescriptor model = ModuleComposition.CreateLoader().Inspect(context.GetFixturePath($"gguf/{file}"));
            AssertEx.Equal(status, model.Capability.Format);
            AssertEx.Equal(SupportStatus.NotEvaluated, model.Capability.Architecture);
            AssertEx.Equal(SupportStatus.NotEvaluated, model.Capability.Compute);
            AssertEx.Equal(error, model.Capability.Issues.Single().Code);
            AssertEx.True(model.Capability.Issues[0].Offset.HasValue);
            AssertEx.True(model.Document is null && model.EstimatedModelBytes is null);
        }
    }

    private sealed class GuardedStream(byte[] bytes, long virtualLength, int dataOffset, int lutOffset) : MemoryStream(bytes, false)
    {
        internal int BytesRead { get; private set; }
        internal Action? OnRead { get; init; }
        internal int MaxReadSize { get; init; } = int.MaxValue;
        public override long Length => virtualLength;
        public override int Read(Span<byte> buffer)
        {
            OnRead?.Invoke();
            long end = Position + buffer.Length;
            AssertEx.True(end <= dataOffset || (lutOffset >= 0 && Position >= lutOffset && end <= lutOffset + 1024), "Read outside directory or LUT.");
            int count = base.Read(buffer[..Math.Min(buffer.Length, MaxReadSize)]); BytesRead += count; return count;
        }
    }

    private static void BoundedReads(TestContext context)
    {
        var wire = new JevTestBytes().Build();
        using GuardedStream stream = new(wire.Bytes, wire.Bytes.Length, wire.DataOffset, wire.LutOffset);
        AssertEx.Equal(SupportStatus.Supported, ModuleComposition.CreateLoader().Inspect(stream).Capability.Compute);
        AssertEx.True(stream.BytesRead <= wire.DataOffset + 1024 && stream.CanRead);
        using GuardedStream shortReads = new(wire.Bytes, wire.Bytes.Length, wire.DataOffset, wire.LutOffset) { MaxReadSize = 7 };
        AssertEx.Equal(SupportStatus.Supported, ModuleComposition.CreateLoader().Inspect(shortReads).Capability.Compute);
        // A 512 MiB range is proven using Length. No allocation or read of that weight body is allowed.
        byte[] directory = GgufTestBytes.Build([JevTestBytes.Text("general.architecture", "future")], [new("large", [512UL * 1024 * 1024], 24, 0)]);
        using GuardedStream sparse = new(directory, directory.Length + 512L * 1024 * 1024, directory.Length, -1);
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        ModelDescriptor large = ModuleComposition.CreateLoader().Inspect(sparse);
        long delta = GC.GetAllocatedBytesForCurrentThread() - allocated;
        AssertEx.Equal(512UL * 1024 * 1024, large.WeightBytes);
        AssertEx.True(sparse.BytesRead <= directory.Length && delta < 1024 * 1024, $"Inspection allocated {delta} bytes.");
    }

    private static void NonFileInput(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        foreach (bool readable in new[] { false, true })
        {
            using UnusableModelStream stream = new(readable);
            ModelDescriptor result = loader.Inspect(stream);
            AssertEx.Equal(EngineError.IoError, result.Capability.Issues.Single().Code);
            AssertEx.Equal(FormatStatus.Partial, result.Capability.Format);
            AssertEx.Equal(SupportStatus.NotEvaluated, result.Capability.Compute);
            AssertEx.True(result.FileBytes is null && result.Document is null);
            AssertEx.True(!stream.Closed, "Inspect must retain caller stream ownership.");
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
            AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
        if (OperatingSystem.IsWindows())
        {
            ModelDescriptor nul = loader.Inspect("NUL");
            AssertEx.Equal(EngineError.IoError, nul.Capability.Issues.Single().Code);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
            int mappings = 0;
            ModelLoader loading = ModuleComposition.CreateLoader(null, null, stream => { mappings++; return new(stream); });
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loading.Load("NUL"), e => e.Code, EngineError.IoError);
            AssertEx.Equal(0, mappings);
            AssertEx.Equal(0L, loading.Budget.ReservedBytes);
            AssertEx.Equal(0, loading.Budget.ActiveSessions);
            using (loading.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")))
                AssertEx.True(loading.Budget.ReservedBytes > 0);
            AssertEx.Equal(0L, loading.Budget.ReservedBytes);
        }
    }

    // Length/Read/Seek may never be touched when the model input lacks required capabilities.
    private sealed class UnusableModelStream(bool readable) : Stream
    {
        internal bool Closed { get; private set; }
        public override bool CanRead => readable;
        public override bool CanSeek => !readable;
        public override bool CanWrite => false;
        public override long Length => throw new TestFailureException("Length accessed before model input capability check.");
        public override long Position { get => throw new TestFailureException("Position accessed."); set => throw new TestFailureException("Position set."); }
        public override int Read(byte[] buffer, int offset, int count) => throw new TestFailureException("Read called.");
        public override long Seek(long offset, SeekOrigin origin) => throw new TestFailureException("Seek called.");
        public override void Flush() => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        protected override void Dispose(bool disposing) { Closed = true; base.Dispose(disposing); }
    }

    private static void IoAndCancellation(TestContext context)
    {
        using TemporaryDirectory temporary = context.CreateTemporaryDirectory();
        string path = Path.Combine(temporary.DirectoryPath, "missing.gguf");
        ModelDescriptor missing = ModuleComposition.CreateLoader().Inspect(path);
        AssertIssue(missing, EngineError.IoError, path);
        AssertEx.Equal(FormatStatus.Partial, missing.Capability.Format);
        AssertEx.Equal(SupportStatus.NotEvaluated, missing.Capability.Compute);
        using CancellationTokenSource source = new(); source.Cancel();
        OperationCanceledException cancelled = AssertEx.Throws<OperationCanceledException>(() => ModuleComposition.CreateLoader().Inspect(path, source.Token));
        AssertEx.Equal(source.Token, cancelled.CancellationToken);
        var wire = new JevTestBytes().Build();
        using CancellationTokenSource during = new();
        using GuardedStream stream = new(wire.Bytes, wire.Bytes.Length, wire.DataOffset, wire.LutOffset) { OnRead = () => during.Cancel() };
        OperationCanceledException midRead = AssertEx.Throws<OperationCanceledException>(() => ModuleComposition.CreateLoader().Inspect(stream, during.Token));
        AssertEx.Equal(during.Token, midRead.CancellationToken);
        using GuardedStream io = new(wire.Bytes, wire.Bytes.Length, wire.DataOffset, wire.LutOffset) { OnRead = () => throw new IOException("test IO") };
        ModelDescriptor failed = ModuleComposition.CreateLoader().Inspect(io);
        AssertEx.Equal(EngineError.IoError, failed.Capability.Issues.Single().Code);
        AssertEx.Equal(SupportStatus.NotEvaluated, failed.Capability.Architecture);
        AssertEx.Equal(SupportStatus.NotEvaluated, failed.Capability.Compute);
        AssertEx.Equal(0, failed.Capability.Tensors.Count);
        AssertEx.True(failed.Document is null);
        using CancellationTokenSource atLut = new();
        GuardedStream? lutCancellation = null;
        using (lutCancellation = new(wire.Bytes, wire.Bytes.Length, wire.DataOffset, wire.LutOffset)
        { OnRead = () => { if (lutCancellation!.Position >= wire.LutOffset) atLut.Cancel(); } })
        {
            OperationCanceledException lutCancelled = AssertEx.Throws<OperationCanceledException>(() => ModuleComposition.CreateLoader().Inspect(lutCancellation, atLut.Token));
            AssertEx.Equal(atLut.Token, lutCancelled.CancellationToken);
        }
        JevTestBytes invalid = new(); invalid.Metadata.RemoveAll(m => m.Name == "maomi.reference_revision");
        var invalidWire = invalid.Build();
        GuardedStream? lutIo = null;
        using (lutIo = new(invalidWire.Bytes, invalidWire.Bytes.Length, invalidWire.DataOffset, invalidWire.LutOffset)
        { OnRead = () => { if (lutIo!.Position >= invalidWire.LutOffset) throw new IOException("LUT test IO"); } })
        {
            ModelDescriptor result = ModuleComposition.CreateLoader().Inspect(lutIo);
            AssertLutFailureFacts(result, FormatStatus.Partial, invalidWire.Bytes.Length);
            AssertIssue(result, EngineError.InvalidModelSchema, "maomi.reference_revision");
            AssertIssue(result, EngineError.IoError, "jev.sigmoid_lut");
            AssertEx.Equal(2, result.Capability.Issues.Count);
            AssertEx.Equal((ulong)invalidWire.LutOffset, result.Capability.Issues.Single(i => i.Code == EngineError.IoError).Offset);
        }
        using GuardedStream premature = new(wire.Bytes[..(wire.LutOffset + 100)], wire.Bytes.Length, wire.DataOffset, wire.LutOffset);
        ModelDescriptor truncated = ModuleComposition.CreateLoader().Inspect(premature);
        AssertLutFailureFacts(truncated, FormatStatus.Invalid, wire.Bytes.Length);
        AssertIssue(truncated, EngineError.TruncatedFile, "jev.sigmoid_lut");
        AssertEx.Equal((ulong)(wire.LutOffset + 100), truncated.Capability.Issues.Single().Offset);
    }

    private static void AssertLutFailureFacts(ModelDescriptor model, FormatStatus format, int fileBytes)
    {
        AssertEx.Equal(format, model.Capability.Format);
        AssertEx.Equal(SupportStatus.Supported, model.Capability.Architecture);
        AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Compute);
        AssertEx.Equal("maomijev", model.Architecture);
        AssertEx.Equal("jev.int8-recurrent.v1", model.Profile);
        AssertEx.Equal(3U, model.FileVersion);
        AssertEx.Equal((ulong)fileBytes, model.FileBytes);
        AssertEx.Equal(6, model.Document!.Tensors.Count);
        AssertEx.Equal(6, model.Capability.Tensors.Count);
        for (int i = 0; i < 6; i++)
        {
            AssertEx.Equal(model.Document.Tensors[i], model.Capability.Tensors[i].Tensor);
            AssertEx.Equal(SupportStatus.Supported, model.Capability.Tensors[i].StorageLayout);
            AssertEx.Equal(SupportStatus.Unsupported, model.Capability.Tensors[i].Compute);
        }
        AssertEx.Equal(22032UL, model.WeightBytes);
        AssertEx.True(model.GetJevProfile() is null);
    }

    private static void Immutable(TestContext context)
    {
        ModelDescriptor model = Inspect(new JevTestBytes());
        AssertEx.Throws<NotSupportedException>(() => ((IList<byte>)model.GetJevProfile()!.SigmoidLut)[0] = 9);
        AssertEx.Throws<NotSupportedException>(() => ((IList<GgufTensorInfo>)model.GetJevProfile()!.Tensors).Clear());
        AssertEx.Throws<NotSupportedException>(() => ((IList<CapabilityIssue>)model.Capability.Issues).Clear());
        AssertEx.Throws<NotSupportedException>(() => ((IList<TensorCapability>)model.Capability.Tensors).Clear());
        AssertEx.True(model.GetJevProfile()!.SigmoidLut is not byte[]);
        AssertEx.True(model.Document is not null);
    }

    private static void Options(TestContext context)
    {
        EngineOptions defaults = new();
        AssertEx.Equal(64L * 1024 * 1024, defaults.MaxControlledBytes); AssertEx.Equal(128, defaults.MaxSessions);
        // Task 6 enforces conservative parsing admission, including for Inspect.
        using MemoryStream stream = new(new JevTestBytes().Build().Bytes, false);
        AssertEx.Equal(EngineError.BudgetExceeded, ModuleComposition.CreateLoader(new() { MaxControlledBytes = 1, MaxSessions = 1 }).Inspect(stream).Capability.Issues.Single().Code);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => ModuleComposition.CreateLoader(new() { MaxControlledBytes = 0 }));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => ModuleComposition.CreateLoader(new() { MaxSessions = 0 }));
        AssertEx.Throws<ArgumentNullException>(() => ModuleComposition.CreateLoader(new() { GgufReadLimits = null! }));
        using MemoryStream limited = new(new JevTestBytes().Build().Bytes, false);
        ModelDescriptor rejected = ModuleComposition.CreateLoader(new() { GgufReadLimits = new() { MaxTensorCount = 0 } }).Inspect(limited);
        AssertEx.Equal(FormatStatus.Partial, rejected.Capability.Format);
        AssertEx.Equal(EngineError.LimitExceeded, rejected.Capability.Issues.Single().Code);
    }
}


