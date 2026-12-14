using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Tests.Memory;

internal static class LeaseArenaTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("lease-arena-single-owner-and-no-double-reservation", Ownership),
        new("lease-arena-validation-cancel-allocation-failure", Failures),
        new("lease-arena-concurrent-close-held-read", HeldRead),
        new("lease-arena-reentrant-close-preserves-borrow", Reentrant),
        new("lease-arena-creation-close-and-model-closing", CreationClose),
    ];

    private static void Ownership(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(new() { GgufReadLimits = new() { MaxTensorCount = 6, MaxMetadataBytes = 16384 } });
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        using LoadedModel model = loader.Load(path);
        // Make resident + sessions exceed the parse peak without changing accounting policy.
        List<ModelLease> leases = [];
        try
        {
            while (loader.Budget.ReservedBytes <= loader.ParseReservationBytes) leases.Add(model.AcquireSessionLease(JevRuntime.Instance));
            ModelLease lease = leases[0], other = leases[1];
            long expected = model.ControlledBytes + leases.Count * 2048L;
            long highwater = loader.Budget.HighWaterBytes;
            WorkspaceArena arena = lease.CreateWorkspace(128, 64, default);
            AssertEx.Equal(expected, loader.Budget.ReservedBytes); AssertEx.Equal(highwater, loader.Budget.HighWaterBytes);
            AssertEx.Throws<InvalidOperationException>(() => lease.CreateWorkspace(1, 1, default));
            AssertEx.Throws<InvalidOperationException>(() => arena.GetSpan(0, 1));
            AssertEx.Throws<ArgumentException>(() => other.WithWorkspaceBytes(arena, 0, 1, static (_, _) => { }, 0));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.WithWorkspaceBytes(arena, 127, 2, static (_, _) => { }, 0));
            AssertEx.Throws<ArgumentNullException>(() => lease.WithWorkspaceBytes(arena, 0, 1, null!, 0));
            AssertEx.Throws<InvalidOperationException>(() => lease.WithWorkspaceBytes(arena, 0, 1, static (_, _) => throw new InvalidOperationException("borrow failure"), 0));
            lease.WithWorkspaceBytes(arena, 0, 128, static (bytes, _) =>
            {
                bytes.Fill(17);
                unsafe { fixed (byte* pointer = bytes) AssertEx.Equal(0UL, (ulong)pointer % 64); }
            }, 0);
            lease.WithWorkspaceBytes(arena, 0, 128, static (bytes, _) => { foreach (byte value in bytes) AssertEx.Equal((byte)17, value); }, 0);
            // Carry the whole borrowed workspace as ref-struct state into a synchronous tensor callback.
            lease.WithWorkspaceBytes(arena, 0, 128, static (bytes, owner) => owner.WithTensorBytes(0, 0, 128,
                static (weights, workspace) => { weights.CopyTo(workspace); AssertEx.True(workspace.SequenceEqual(weights)); }, bytes), lease);
            arena.Dispose(); arena.Dispose();
            AssertEx.Equal(expected - 2048, loader.Budget.ReservedBytes);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.CreateWorkspace(1, 1, default), e => e.Code, EngineError.Disposed);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.WithWorkspaceBytes(arena, 0, 1, static (_, _) => { }, 0), e => e.Code, EngineError.Disposed);
        }
        finally { foreach (ModelLease lease in leases) lease.Dispose(); }
        AssertEx.Equal(model.ControlledBytes, loader.Budget.ReservedBytes);
    }

    private static void Failures(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        using LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using (ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance))
        {
            AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.CreateWorkspace(-1, 64, default));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => lease.CreateWorkspace(1, 3, default));
            AssertEx.Throws<OverflowException>(() => lease.CreateWorkspace(int.MaxValue, 64, default));
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.CreateWorkspace(2048, 1, default), e => e.Code, EngineError.BudgetExceeded);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.CreateWorkspace(2000, 64, default), e => e.Code, EngineError.BudgetExceeded);
            WorkspaceArena arena = lease.CreateWorkspace(2048 - WorkspaceArena.OwnedHeaderAllowanceBytes, 1, default);
            AssertEx.Equal(2048 - WorkspaceArena.OwnedHeaderAllowanceBytes, arena.CapacityBytes);
        }
        foreach (int failure in new[] { 0, 1, 2 })
        {
            using CancellationTokenSource cancel = new();
            using ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance);
            if (failure == 0) cancel.Cancel();
            if (failure == 0) AssertEx.Throws<OperationCanceledException>(() => lease.CreateWorkspace(16, 64, cancel.Token));
            else if (failure == 1) AssertEx.Throws<OutOfMemoryException>(() => lease.CreateWorkspace(16, 64, default, static _ => throw new OutOfMemoryException("injected")));
            else AssertEx.Throws<OperationCanceledException>(() => lease.CreateWorkspace(16, 64, cancel.Token, length => { cancel.Cancel(); return GC.AllocateArray<byte>(length, pinned: true); }));
            AssertEx.Throws<InvalidOperationException>(() => lease.CreateWorkspace(16, 64, default));
            AssertEx.Equal(model.ControlledBytes + 2048, loader.Budget.ReservedBytes);
        }
        AssertEx.Equal(model.ControlledBytes, loader.Budget.ReservedBytes);
    }

    private static void HeldRead(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance); WorkspaceArena arena = lease.CreateWorkspace(128, 64, default);
        using ManualResetEventSlim entered = new(), proceed = new();
        Task read = Task.Run(() => lease.WithWorkspaceBytes(arena, 0, 128, static (bytes, state) =>
        {
            bytes.Fill(9); state.Entered.Set(); state.Proceed.Wait();
            foreach (byte value in bytes) AssertEx.Equal((byte)9, value);
        }, (Entered: entered, Proceed: proceed)));
        try
        {
            AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10)));
            model.Dispose(); Parallel.Invoke(lease.Dispose, arena.Dispose, lease.Dispose);
            AssertEx.Equal(model.ControlledBytes + 2048, loader.Budget.ReservedBytes);
            AssertEx.Equal(0, model.MappingDisposeCount);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => model.AcquireSessionLease(JevRuntime.Instance), e => e.Code, EngineError.ModelClosing);
        }
        finally { proceed.Set(); }
        read.GetAwaiter().GetResult();
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(1, model.MappingDisposeCount);
    }

    private static void Reentrant(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance); WorkspaceArena arena = lease.CreateWorkspace(16, 64, default);
        lease.WithTensorBytes(0, 0, 1, static (weight, state) => state.Lease.WithWorkspaceBytes(state.Arena, 0, 16, static (bytes, nested) =>
        {
            bytes.Fill(31); nested.Model.Dispose(); nested.Arena.Dispose(); nested.Lease.Dispose();
            AssertEx.Equal(nested.Model.ControlledBytes + 2048, nested.Budget.ReservedBytes);
            AssertEx.Equal(0, nested.Model.MappingDisposeCount);
            foreach (byte value in bytes) AssertEx.Equal((byte)31, value);
        }, state), (Model: model, Lease: lease, Arena: arena, Budget: loader.Budget));
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(1, model.MappingDisposeCount);
    }

    private static void CreationClose(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ModelLease lease = model.AcquireSessionLease(JevRuntime.Instance); model.Dispose();
        // An admitted session may create its scratch after model admission has closed.
        WorkspaceArena arena = lease.CreateWorkspace(16, 64, default);
        lease.WithWorkspaceBytes(arena, 0, 1, static (bytes, _) => bytes[0] = 3, 0);
        lease.Dispose(); AssertEx.Equal(0L, loader.Budget.ReservedBytes);

        model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")); lease = model.AcquireSessionLease(JevRuntime.Instance);
        model.Dispose();
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.CreateWorkspace(16, 64, default, length =>
        {
            lease.Dispose();
            AssertEx.Equal(model.ControlledBytes + 2048, loader.Budget.ReservedBytes);
            AssertEx.Equal(0, model.MappingDisposeCount);
            return GC.AllocateArray<byte>(length, pinned: true);
        }), e => e.Code, EngineError.Disposed);
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(1, model.MappingDisposeCount);

        model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")); lease = model.AcquireSessionLease(JevRuntime.Instance);
        using ManualResetEventSlim entered = new(), proceed = new(), closing = new();
        Task<WorkspaceArena> create = Task.Run(() => lease.CreateWorkspace(16, 64, default, length =>
        {
            entered.Set(); proceed.Wait(); return GC.AllocateArray<byte>(length, pinned: true);
        }));
        Task? close = null;
        try
        {
            AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10)));
            model.Dispose();
            close = Task.Run(() => { closing.Set(); lease.Dispose(); });
            AssertEx.True(closing.Wait(TimeSpan.FromSeconds(10)));
            AssertEx.Equal(model.ControlledBytes + 2048, loader.Budget.ReservedBytes);
        }
        finally { proceed.Set(); }
        create.GetAwaiter().GetResult(); close!.GetAwaiter().GetResult();
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(1, model.MappingDisposeCount);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => lease.CreateWorkspace(16, 64, default), e => e.Code, EngineError.Disposed);
    }
}
