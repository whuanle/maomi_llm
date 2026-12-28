using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Tests.Formats;
using System.Buffers.Binary;

namespace Maomi.LLM.Runtime.Tests.Memory;

internal static class LifetimeTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("load-leases-close-and-mapping-lifetime", Lifetime),
        new("mapped-reference-bytes-offsets-and-readonly", MappedReference),
        new("transient-packing-view-and-original-read", TransientPackingView),
        new("load-format-schema-io-cancel-rollback", Rollback),
        new("load-mapping-failure-and-post-map-cancel", MappingFailure),
        new("same-handle-and-file-lock-lifetime", SameHandle),
        new("lease-active-read-defers-reclamation", ActiveRead),
        new("lease-reentrant-disposal-keeps-span-valid", Reentrant),
        new("lease-stack-state-failure-unwinds-both-borrows", StackStateFailure),
        new("lease-close-admission-race", AdmissionRace),
        new("hundred-load-read-close-cycles", Repeated),
        new("load-allocation-below-whole-weight-copy", Allocation),
    ];

    private static void Lifetime(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        AssertEx.Equal(1, loader.Budget.ActiveSessions);
        model.Dispose(); model.Dispose();
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.AcquireSessionLease(JevRuntime.Instance), e => e.Code, EngineError.ModelClosing);
        lease.WithTensorBytes(0, 0, 1, static (bytes, _) => AssertEx.Equal(1, bytes.Length), 0);
        AssertEx.Equal(0, model.MappingDisposeCount);
        lease.Dispose(); lease.Dispose();
        AssertEx.Equal(1, model.MappingDisposeCount); AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        AssertEx.Equal(0, loader.Budget.ActiveSessions);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.WithTensorBytes(0, 0, 1, static (_, _) => { }, 0), e => e.Code, EngineError.Disposed);
    }

    private static void MappedReference(TestContext context)
    {
        byte[] expected = File.ReadAllBytes(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLoader loader = ModuleComposition.CreateLoader();
        using LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        AssertEx.Equal(22880L, model.MappedFileBytes);
        AssertEx.Equal(22032UL, model.Descriptor.WeightBytes);
        AssertEx.Equal(checked((long)model.Descriptor.EstimatedModelBytes!.Value + 4096), model.ControlledBytes);
        AssertEx.Equal(model.ControlledBytes, loader.Budget.ReservedBytes);
        Console.WriteLine($"Memory policy sample: parse={loader.ParseReservationBytes}, reader={model.Descriptor.Document!.AccountedMetadataBytes}, metadata={model.Descriptor.EstimatedMetadataBytes}, constants={model.Descriptor.EstimatedConstantBytes}, resident={model.ControlledBytes}, highwater={loader.Budget.HighWaterBytes}");
        AssertEx.Equal(loader.ParseReservationBytes + JevRuntime.Adapter.ValidationAllowanceBytes, loader.Budget.HighWaterBytes);
        using ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        for (int i = 0; i < 6; i++)
        {
            var tensor = model.GetJevProfile().Tensors[i];
            int length = checked((int)tensor.ByteLength!.Value);
            int start = checked((int)(model.Descriptor.Document!.DataOffset + tensor.RelativeOffset));
            lease.WithTensorBytes(i, 0, length, static (bytes, state) =>
                AssertEx.True(bytes.SequenceEqual(state.Expected.AsSpan(state.Start, state.Length))), (Expected: expected, Start: start, Length: length));
            lease.WithTensorBytes(i, length, 0, static (bytes, _) => AssertEx.Equal(0, bytes.Length), 0);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(i, length, 1, static (_, _) => { }, 0));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(i, long.MaxValue, int.MaxValue, static (_, _) => { }, 0));
        }
        lease.WithTensorBytes(5, 0, 1024, static (bytes, lut) =>
        {
            for (int i = 0; i < 256; i++) AssertEx.Equal((int)lut[i], BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(i * 4, 4)));
        }, model.GetJevProfile().SigmoidLut);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(-1, 0, 1, static (_, _) => { }, 0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(6, 0, 1, static (_, _) => { }, 0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(0, -1, 1, static (_, _) => { }, 0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithTensorBytes(0, 0, -1, static (_, _) => { }, 0));
        AssertEx.Throws<ArgumentNullException>(() => lease.WithTensorBytes(0, 0, 1, null!, 0));
        AssertEx.Throws<InvalidOperationException>(() => lease.WithTensorBytes(0, 0, 1, static (_, _) => throw new InvalidOperationException(), 0));
        lease.WithTensorBytes(0, 0, 1, static (bytes, _) => AssertEx.Equal(1, bytes.Length), 0);
        AssertEx.True(File.ReadAllBytes(context.GetFixturePath("jev/maomi-jev-reference.gguf")).SequenceEqual(expected));
    }

    private static void TransientPackingView(TestContext context)
    {
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        var descriptor = ModuleComposition.CreateLoader().Inspect(path);
        using var mapping = new WeightMapping(File.OpenRead(path));
        var scope = new AdapterScope();
        ModelLoadContext Load() => new(mapping, descriptor.Document!, descriptor.ValidatedProfile!, scope);

        var tensor = descriptor.ValidatedProfile!.Tensors[0];
        int start = checked((int)(descriptor.Document!.DataOffset + tensor.RelativeOffset));
        int length = checked((int)tensor.ByteLength!.Value);
        var expected = File.ReadAllBytes(path).AsSpan(start + 13, length - 13).ToArray();
        Load().WithTransientTensorBytes(0, 13, expected.Length, static (bytes, data) => AssertEx.True(bytes.SequenceEqual(data)), expected);
        Load().WithTransientTensorBytes(0, length, 0, static (bytes, _) => AssertEx.True(bytes.IsEmpty), 0);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => Load().WithTransientTensorBytes(0, length, 1, static (_, _) => { }, 0));

        int calls = 0;
        AssertEx.Throws<IOException>(() => Load().WithTransientTensorBytes(0, 0, length, (_, _) =>
        {
            calls++;
            throw new IOException("packing callback failure");
        }, 0));
        AssertEx.Equal(1, calls);
        Load().WithTensorBytes(0, 13, expected.Length, static (bytes, data) => AssertEx.True(bytes.SequenceEqual(data)), expected);

        Load().PreferSparseTensorReads(0);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => Load().PreferSparseTensorReads(-1));
        Load().WithTensorBytes(0, 13, expected.Length, (outer, _) =>
        {
            // Crossing the recycling threshold must leave the outer span valid, even on failure.
            // Keep the builder on its owning thread. Concurrent readers use the
            // same absolute byte range as a model lease would after publication.
            var readers = Task.Factory.StartNew(() =>
            {
                for (int i = 0; i < 1024; i++)
                    mapping.WithBytes(start + 14, expected.Length - 1,
                        static (bytes, data) => AssertEx.True(bytes.SequenceEqual(data.AsSpan(1))), expected);
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            AssertEx.True(readers.Wait(TimeSpan.FromSeconds(10)));
            AssertEx.Throws<IOException>(() => Load().WithTensorBytes(0, 0, length,
                static (_, _) => throw new IOException("sparse callback failure"), 0));
            AssertEx.True(outer.SequenceEqual(expected));
        }, 0);
        Load().WithTensorBytes(0, 13, expected.Length, static (bytes, data) => AssertEx.True(bytes.SequenceEqual(data)), expected);
        Load().WithTensorBytes(0, 13, expected.Length, (bytes, _) =>
        {
            mapping.Dispose();
            AssertEx.True(bytes.SequenceEqual(expected));
        }, 0);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Load().WithTensorBytes(0, 0, 1, static (_, _) => { }, 0),
            e => e.Code, EngineError.Disposed);
        scope.Active = false;
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Load().PreferSparseTensorReads(0),
            e => e.Code, EngineError.Disposed);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Load().WithTransientTensorBytes(0, 0, 1, static (_, _) => { }, 0),
            e => e.Code, EngineError.Disposed);
    }

    private static void Rollback(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        string reference = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        using TemporaryDirectory temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "model.gguf");
        void Fails(string file, EngineError code)
        {
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(file), e => e.Code, code);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
        Fails(Path.Combine(temp.DirectoryPath, "missing"), EngineError.IoError);
        Fails(temp.DirectoryPath, EngineError.IoError);
        File.WriteAllBytes(path, [1, 2, 3]); Fails(path, EngineError.TruncatedFile);
        File.WriteAllBytes(path, [0, 0, 0, 0]); Fails(path, EngineError.InvalidFormat);
        Fails(context.GetFixturePath("gguf/manual-i8.gguf"), EngineError.UnsupportedArchitecture);
        JevTestBytes schema = new(); schema.Metadata.RemoveAll(m => m.Name == "maomi.jev.model_gen");
        File.WriteAllBytes(path, schema.Build().Bytes); Fails(path, EngineError.InvalidModelSchema);
        JevTestBytes profile = new(); profile.Set(JevTestBytes.Text("maomi.profile", "future"));
        File.WriteAllBytes(path, profile.Build().Bytes); Fails(path, EngineError.UnsupportedProfile);
        File.WriteAllBytes(path, new JevTestBytes().Build(2, 256).Bytes); Fails(path, EngineError.InvalidModelSchema);
        JevTestBytes unknown = new(); unknown.Tensors[0] = unknown.Tensors[0] with { Type = uint.MaxValue };
        File.WriteAllBytes(path, unknown.Build().Bytes); Fails(path, EngineError.UnsupportedTensorType);
        File.WriteAllBytes(path, [71, 71, 85, 70, 2, 0, 0, 0]); Fails(path, EngineError.UnsupportedVersion);
        using CancellationTokenSource cancel = new(); cancel.Cancel();
        AssertEx.Equal(cancel.Token, AssertEx.Throws<OperationCanceledException>(() => loader.Load(reference, cancel.Token)).CancellationToken);
        AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        ModelLoader limited = ModuleComposition.CreateLoader(new() { GgufReadLimits = new() { MaxTensorCount = 0 } });
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => limited.Load(reference), e => e.Code, EngineError.LimitExceeded);
        AssertEx.Equal(0L, limited.Budget.ReservedBytes);
        ModelLoader tiny = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 1 });
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => tiny.Load(reference), e => e.Code, EngineError.BudgetExceeded);
        AssertEx.Equal(0L, tiny.Budget.ReservedBytes);
        using (loader.Load(reference)) AssertEx.True(loader.Budget.ReservedBytes > 0);
        AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        // The failed read handle was closed: replace/overwrite with an exclusive writer succeeds.
        using FileStream exclusive = new(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    private static void MappingFailure(TestContext context)
    {
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        FileStream? received = null;
        ModelLoader io = ModuleComposition.CreateLoader(null, null, stream => { received = stream; throw new IOException("injected mapping failure"); });
        EngineException error = AssertEx.ThrowsWithCode<EngineException, EngineError>(() => io.Load(path), e => e.Code, EngineError.IoError);
        AssertEx.True(error.InnerException is IOException); AssertEx.True(received!.SafeFileHandle.IsClosed);
        AssertEx.Equal(0L, io.Budget.ReservedBytes);
        ModelLoader actualFailure = ModuleComposition.CreateLoader(null, null, stream => { received = stream; stream.Dispose(); return new WeightMapping(stream); });
        AssertEx.Throws<ObjectDisposedException>(() => actualFailure.Load(path));
        AssertEx.True(received!.SafeFileHandle.IsClosed); AssertEx.Equal(0L, actualFailure.Budget.ReservedBytes);
        using CancellationTokenSource cancel = new();
        WeightMapping? mapping = null;
        ModelLoader cancelled = ModuleComposition.CreateLoader(null, null, stream => { received = stream; mapping = new(stream); cancel.Cancel(); return mapping; });
        AssertEx.Equal(cancel.Token, AssertEx.Throws<OperationCanceledException>(() => cancelled.Load(path, cancel.Token)).CancellationToken);
        AssertEx.True(received!.SafeFileHandle.IsClosed); AssertEx.Equal(0L, cancelled.Budget.ReservedBytes);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => mapping!.WithBytes(0, 1, static (_, _) => { }, 0), e => e.Code, EngineError.Disposed);
    }

    private static void SameHandle(TestContext context)
    {
        using TemporaryDirectory temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "model.gguf");
        File.Copy(context.GetFixturePath("jev/maomi-jev-reference.gguf"), path);
        FileStream? handle = null;
        ModelLoader loader = ModuleComposition.CreateLoader(null, null, stream =>
        {
            handle = stream;
            AssertEx.Equal(22880L, stream.Length); AssertEx.True(stream.Position > 0);
            if (OperatingSystem.IsWindows())
                AssertEx.Throws<IOException>(() => { using FileStream writer = new(path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite); });
            return new(stream);
        });
        LoadedModel model = loader.Load(path);
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        model.Dispose(); AssertEx.True(!handle!.SafeFileHandle.IsClosed);
        lease.WithTensorBytes(5, 1020, 4, static (bytes, _) => AssertEx.Equal(4, bytes.Length), 0);
        lease.Dispose(); AssertEx.True(handle.SafeFileHandle.IsClosed);
        using FileStream exclusive = new(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    private static void ActiveRead(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        using ManualResetEventSlim reading = new(), proceed = new();
        Task read = Task.Run(() => lease.WithTensorBytes(0, 0, 16384, static (bytes, state) =>
        {
            byte first = bytes[0], last = bytes[^1]; state.Reading.Set(); state.Proceed.Wait();
            AssertEx.Equal(first, bytes[0]); AssertEx.Equal(last, bytes[^1]);
        }, (Reading: reading, Proceed: proceed)));
        try
        {
            AssertEx.True(reading.Wait(TimeSpan.FromSeconds(10)));
            model.Dispose(); lease.Dispose();
            AssertEx.Equal(0, model.MappingDisposeCount); AssertEx.Equal(1, loader.Budget.ActiveSessions);
            AssertEx.True(loader.Budget.ReservedBytes > model.ControlledBytes);
        }
        finally { proceed.Set(); }
        read.GetAwaiter().GetResult();
        AssertEx.Equal(1, model.MappingDisposeCount); AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        AssertEx.Equal(0, loader.Budget.ActiveSessions);
    }

    private static void Reentrant(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        lease.WithTensorBytes(0, 0, 16384, static (bytes, state) =>
        {
            byte last = bytes[^1]; state.Model.Dispose(); state.Lease.Dispose();
            AssertEx.Equal(0, state.Model.MappingDisposeCount); AssertEx.Equal(last, bytes[^1]);
            AssertEx.Equal(state.Model.ControlledBytes + 2048, state.Budget.ReservedBytes);
            AssertEx.Equal(1, state.Budget.ActiveSessions);
        }, (Model: model, Lease: lease, Budget: loader.Budget));
        AssertEx.Equal(1, model.MappingDisposeCount); AssertEx.Equal(0L, loader.Budget.ReservedBytes);
    }

    private static void StackStateFailure(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        using LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
        Span<byte> state = stackalloc byte[1];
        state.Clear();
        try
        {
            lease.WithTensorBytes(-1, 0, 1, static (_, _) => { }, state);
            throw new InvalidOperationException("Invalid slot was accepted.");
        }
        catch (ArgumentOutOfRangeException) { }
        try
        {
            lease.WithTensorBytes(0, 0, 1, (bytes, destination) =>
            {
                model.Dispose();
                lease.Dispose();
                AssertEx.Equal(0, model.MappingDisposeCount);
                destination[0] = bytes.IsEmpty ? (byte)0 : (byte)1;
                throw new OperationCanceledException();
            }, state);
            throw new InvalidOperationException("Callback exception was lost.");
        }
        catch (OperationCanceledException) { }
        AssertEx.Equal((byte)1, state[0]);
        AssertEx.Equal(1, model.MappingDisposeCount);
        AssertEx.Equal(0L, loader.Budget.ReservedBytes);
    }

    private static void AdmissionRace(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        for (int i = 0; i < 32; i++)
        {
            LoadedModel model = loader.Load(path);
            using Barrier barrier = new(3);
            ModelLease? admitted = null;
            Task acquire = Task.Run(() =>
            {
                barrier.SignalAndWait();
                try { admitted = model.AcquireSessionLease(JevRuntime.Instance); }
                catch (EngineException error) when (error.Code == EngineError.ModelClosing) { }
            });
            Task close = Task.Run(() => { barrier.SignalAndWait(); model.Dispose(); });
            barrier.SignalAndWait(); Task.WaitAll(acquire, close);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.AcquireSessionLease(JevRuntime.Instance), e => e.Code, EngineError.ModelClosing);
            if (admitted is not null)
            {
                admitted.WithTensorBytes(0, 0, 1, static (bytes, _) => AssertEx.Equal(1, bytes.Length), 0);
                admitted.Dispose();
            }
            AssertEx.Equal(1, model.MappingDisposeCount); AssertEx.Equal(0L, loader.Budget.ReservedBytes);
            AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
    }

    private static void Repeated(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        for (int i = 0; i < 100; i++)
        {
            LoadedModel model = loader.Load(path);
            using (ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance))
            {
                lease.WithTensorBytes(0, 0, 16384, static (bytes, _) => AssertEx.Equal(16384, bytes.Length), 0);
                model.Dispose(); AssertEx.Equal(0, model.MappingDisposeCount);
            }
            model.Dispose(); AssertEx.Equal(1, model.MappingDisposeCount);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
    }

    private static void Allocation(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        using (loader.Load(path)) { } // Warm JIT and BCL mapping paths before measuring managed allocations.
        long start = GC.GetAllocatedBytesForCurrentThread();
        using (LoadedModel model = loader.Load(path))
        using (ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance))
            lease.WithTensorBytes(0, 0, 16384, static (bytes, _) => AssertEx.Equal(16384, bytes.Length), 0);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - start;
        Console.WriteLine($"Managed allocation sample: load+lease+read+dispose={allocated}");
        AssertEx.True(allocated < 22032, $"Managed allocations {allocated} exceeded the complete weight payload size.");
        AssertEx.Equal(0L, loader.Budget.ReservedBytes);
    }
}
