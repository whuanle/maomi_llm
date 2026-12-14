namespace Maomi.LLM.Runtime.Memory;

/// <summary>Single-owner pinned workspace. Borrowed spans must not outlive this arena or race disposal.
/// The budget covers the physical array payload including alignment padding, not CLR object headers.</summary>
public sealed class WorkspaceArena : IDisposable
{
    private byte[]? _storage;
    private MemoryReservation? _reservation;
    private readonly ModelLease? _owner;
    private readonly int _start;
    // Conservative policy for the pinned array, arena object and owner bookkeeping.
    // Owned arenas consume this from the existing session allowance; standalone policy is unchanged.
    internal const int OwnedHeaderAllowanceBytes = 256;
    public int CapacityBytes { get; }
    public int Alignment { get; }
    public int ReservedBytes { get; }
    public unsafe WorkspaceArena(MemoryBudget budget, int capacityBytes, int alignment = 64, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(budget);
        ArgumentOutOfRangeException.ThrowIfNegative(capacityBytes);
        ValidateAlignment(alignment);
        cancellationToken.ThrowIfCancellationRequested();
        CapacityBytes = capacityBytes; Alignment = alignment;
        ReservedBytes = capacityBytes == 0 ? 0 : checked(capacityBytes + alignment - 1);
        MemoryReservation reservation = budget.Reserve(ReservedBytes);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            byte[] storage = GC.AllocateArray<byte>(ReservedBytes, pinned: true);
            if (storage.Length != 0)
            {
                fixed (byte* pointer = storage) _start = (int)((0 - (nuint)pointer) & (nuint)(alignment - 1));
            }
            cancellationToken.ThrowIfCancellationRequested();
            _storage = storage; _reservation = reservation;
        }
        catch { reservation.Dispose(); throw; }
    }

    // Only ModelLease calls this after checking its session allowance. There is no transferable
    // reservation or adoption API, and this constructor never reserves from MemoryBudget.
    internal unsafe WorkspaceArena(ModelLease owner, int capacityBytes, int alignment, int physicalBytes,
        CancellationToken cancellationToken, Func<int, byte[]>? allocate)
    {
        _owner = owner; CapacityBytes = capacityBytes; Alignment = alignment; ReservedBytes = physicalBytes;
        cancellationToken.ThrowIfCancellationRequested();
        byte[] storage = allocate is null ? GC.AllocateArray<byte>(physicalBytes, pinned: true) : allocate(physicalBytes);
        if (storage.Length != physicalBytes) throw new InvalidOperationException("Workspace allocation length does not match its allowance.");
        if (storage.Length != 0)
        {
            fixed (byte* pointer = storage) _start = (int)((0 - (nuint)pointer) & (nuint)(alignment - 1));
        }
        cancellationToken.ThrowIfCancellationRequested();
        _storage = storage;
    }
    internal static void ValidateAlignment(int alignment)
    {
        if (alignment <= 0 || (alignment & (alignment - 1)) != 0) throw new ArgumentOutOfRangeException(nameof(alignment), "Alignment must be a positive power of two.");
    }
    public Span<byte> GetSpan(int offset, int length)
    {
        if (_owner is not null) throw new InvalidOperationException("Lease-owned workspaces may only be borrowed through their owner callback.");
        return GetSpanCore(offset, length);
    }
    internal Span<byte> GetOwnedSpan(ModelLease owner, int offset, int length)
    {
        if (!ReferenceEquals(_owner, owner)) throw new ArgumentException("Workspace belongs to another lease.", nameof(owner));
        return GetSpanCore(offset, length);
    }
    private Span<byte> GetSpanCore(int offset, int length)
    {
        byte[] storage = _storage ?? throw new ObjectDisposedException(nameof(WorkspaceArena));
        ArgumentOutOfRangeException.ThrowIfNegative(offset); ArgumentOutOfRangeException.ThrowIfNegative(length);
        if (offset > CapacityBytes || length > CapacityBytes - offset) throw new ArgumentOutOfRangeException(nameof(length));
        return storage.AsSpan(_start + offset, length);
    }
    public void Dispose()
    {
        // Closing an owned arena closes its lease. Active callbacks keep both storage and
        // session allowance alive until their finally exits, including reentrant disposal.
        if (_owner is not null) { _owner.Dispose(); return; }
        ReleaseStorage();
    }
    internal void ReleaseOwnedStorage(ModelLease owner)
    {
        if (!ReferenceEquals(_owner, owner)) throw new ArgumentException("Workspace belongs to another lease.", nameof(owner));
        ReleaseStorage();
    }
    private void ReleaseStorage()
    {
        _storage = null;
        Interlocked.Exchange(ref _reservation, null)?.Dispose();
    }
}
