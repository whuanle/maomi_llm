using System.Buffers;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Memory;

/// <summary>A Core-owned session admission. Active tensor, constants and workspace borrows delay final resource release.</summary>
/// <remarks>Dispose closes new borrowing immediately. Reentrant disposal retains the mapping, constants, arena and allowance until the last callback exits.</remarks>
public abstract class ModelLease : IDisposable
{
    internal static readonly AsyncLocal<Func<int, byte[]>?> TestWorkspaceAllocator = new();
    private readonly object _gate = new();
    private readonly LoadedModel _owner;
    private readonly MemoryReservation _reservation;
    private bool _disposed;
    private bool _released;
    private int _reads;
    private bool _workspaceIssued;
    private WorkspaceArena? _workspace;

    private protected ModelLease(LoadedModel owner, MemoryReservation reservation) { _owner = owner; _reservation = reservation; }

    /// <summary>Creates the single workspace under the existing session allowance, including physical alignment padding and owned headers.</summary>
    /// <exception cref="EngineException">Disposed or the requested payload exceeds the admitted workspace ledger.</exception>
    public WorkspaceArena CreateWorkspace(int capacityBytes, int alignment = 64, CancellationToken cancellationToken = default) =>
        CreateWorkspace(capacityBytes, alignment, cancellationToken, TestWorkspaceAllocator.Value);

    // Allocation injection is internal and used only to verify construction rollback deterministically.
    internal WorkspaceArena CreateWorkspace(int capacityBytes, int alignment, CancellationToken cancellationToken, Func<int, byte[]>? allocate)
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            if (_workspaceIssued) throw new InvalidOperationException("A lease can issue its workspace only once.");
            ArgumentOutOfRangeException.ThrowIfNegative(capacityBytes);
            WorkspaceArena.ValidateAlignment(alignment);
            int physical = checked(capacityBytes + alignment - 1);
            long required = checked((long)physical + WorkspaceArena.OwnedHeaderAllowanceBytes);
            if (required > _reservation.Bytes) throw new EngineException(EngineError.BudgetExceeded,
                "Workspace payload, alignment padding and headers exceed the admitted session allowance.", "workspace");
            _workspaceIssued = true;
            _reads = checked(_reads + 1);
            // The gate keeps concurrent disposal from releasing allowance during allocation.
            // The active read also retains it if an internal allocation checkpoint reenters Dispose.
            // An already admitted lease remains usable when its model closes.
            try
            {
                _workspace = new(this, capacityBytes, alignment, physical, cancellationToken, allocate);
                ThrowIfDisposed();
                return _workspace;
            }
            finally { EndRead(); }
        }
    }

    // Runtime sessions call this synchronously while holding their ModelSession operation gate.
    // No public GetSpan is allowed for owned arenas; the borrow shares mapped-read lifetime.
    internal void WithWorkspaceBytes<TArg>(WorkspaceArena workspace, int offset, int count, SpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action);
        lock (_gate)
        {
            ThrowIfDisposed();
            if (!ReferenceEquals(_workspace, workspace)) throw new ArgumentException("Workspace belongs to another lease.", nameof(workspace));
            _reads = checked(_reads + 1);
        }
        try { action(workspace.GetOwnedSpan(this, offset, count), argument); }
        finally { EndRead(); }
    }

    /// <summary>Synchronously borrows a checked interval in a schema slot. This lease retains its owner until the callback exits.</summary>
    public void WithTensorBytes<TArg>(int tensorIndex, long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            _reads = checked(_reads + 1);
        }
        try { _owner.WithTensorBytes(tensorIndex, offset, count, action, argument); }
        finally
        {
            EndRead();
        }
    }

    public bool BelongsTo(LoadedModel model) => ReferenceEquals(_owner, model);

#if NET8_0
    internal delegate void TensorSpanAction<T>(ReadOnlySpan<byte> bytes, Span<T> state);
    internal void WithTensorBytes<T>(int slot, long offset, int count, TensorSpanAction<T> action, Span<T> state)
    {
        ArgumentNullException.ThrowIfNull(action);
        using var read = BorrowTensor(slot, offset, count);
        action(read.Bytes, state);
    }

    // The typed .NET 8 callbacks keep both the lease and the mapped view alive.
    internal readonly ref struct ReadScope(ModelLease owner)
    {
        public void Dispose() => owner.EndRead();
    }

    internal ReadScope Hold()
    {
        BeginRead();
        return new ReadScope(this);
    }

    // Couple the mapping and lease lifetimes even for a failing range check or callback.
    internal readonly ref struct TensorRead(ModelLease owner, WeightMapping.ReadScope mapping)
    {
        private readonly WeightMapping.ReadScope _mapping = mapping;
        internal ReadOnlySpan<byte> Bytes => _mapping.Bytes;
        public void Dispose()
        {
            try { _mapping.Dispose(); }
            finally { owner.EndRead(); }
        }
    }

    internal TensorRead BorrowTensor(int slot, long offset, int count)
    {
        BeginRead();
        try { return new TensorRead(this, _owner.BorrowTensor(slot, offset, count)); }
        catch { EndRead(); throw; }
    }
#endif

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new EngineException(EngineError.Disposed, "Model lease is disposed.", "lease");
    }

    private protected void BeginRead()
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            _reads = checked(_reads + 1);
        }
    }

    private protected void EndRead()
    {
        bool release;
        lock (_gate) { _reads--; release = TryRelease(); }
        if (release) Release();
    }

    public void Dispose()
    {
        bool release;
        lock (_gate) { _disposed = true; release = TryRelease(); }
        if (release) Release();
    }

    private bool TryRelease()
    {
        if (!_disposed || _released || _reads != 0) return false;
        _released = true;
        return true;
    }

    private void Release()
    {
        try { _workspace?.ReleaseOwnedStorage(this); }
        finally { try { _reservation.Dispose(); } finally { _owner.ReleaseLease(); } }
    }
}


/// <summary>A lease tied to the exact adapter instance and validated profile that created the loaded model.</summary>
/// <remarks>There is no constants getter or transferable memory admission. The profile contains immutable bindings and numeric configuration only.</remarks>
public sealed class ModelLease<TProfile, TConstants> : ModelLease
    where TProfile : ValidatedModelProfile
    where TConstants : LoadedModelConstants
{
    private readonly TConstants _constants;
    internal ModelLease(LoadedModel owner, MemoryReservation reservation, TProfile profile, TConstants constants)
        : base(owner, reservation)
    {
        Profile = profile;
        _constants = constants;
    }

    public TProfile Profile { get; }
#if NET8_0
    internal ReadScope HoldConstants(out TConstants constants)
    {
        constants = _constants;
        return Hold();
    }
#endif
    /// <summary>Synchronously borrows model-owned constants. The callback must not persist the owner; disposal during it is deferred.</summary>
    /// <exception cref="EngineException">Disposed if this lease has already closed borrowing.</exception>
    public void WithConstants<TArg>(ModelConstantsAction<TConstants, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action);
        BeginRead();
        try { action(_constants, argument); }
        finally { EndRead(); }
    }
}

// Logical inference sessions retain a model and one slot, without the legacy session workspace.
internal sealed class InferenceModelLease(LoadedModel owner, MemoryReservation reservation, LoadedModelConstants constants)
    : ModelLease(owner, reservation)
{
#if NET8_0
    internal ReadScope HoldConstants<TConstants>(out TConstants value) where TConstants : LoadedModelConstants
    {
        value = constants as TConstants ?? throw new ArgumentException("Constants type does not match this model.");
        return Hold();
    }
#endif
    internal void WithConstants<TConstants, TArg>(ModelConstantsAction<TConstants, TArg> action, TArg argument)
        where TConstants : LoadedModelConstants
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action);
        BeginRead();
        try
        {
            if (constants is not TConstants typed) throw new ArgumentException("Constants type does not match this model.");
            action(typed, argument);
        }
        finally { EndRead(); }
    }
}
