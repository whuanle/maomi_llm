using Maomi.LLM.Runtime.Execution;
namespace Maomi.LLM.Runtime.Memory;

/// <summary>Shared accounting for controlled allocations and effective weight bytes. This is not an RSS limit.</summary>
public sealed class MemoryBudget
{
    private readonly object _gate = new();
    private long _reservedBytes;
    private long _highWaterBytes;
    private int _activeSessions;

    /// <summary>Zero capacities are allowed: zero-byte ordinary reservations succeed; no session slots are available.</summary>
    public MemoryBudget(long capacityBytes, int sessionCapacity, int maxCpuConcurrency = 1, int maxQueuedCompute = 128)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(capacityBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(sessionCapacity);
        CapacityBytes = capacityBytes;
        SessionCapacity = sessionCapacity;
        CpuScheduler = new(maxCpuConcurrency, maxQueuedCompute);
    }

    public long CapacityBytes { get; }
    public int SessionCapacity { get; }
    /// <summary>Shared across every loader/model using this budget. Caller may close/drain it after its models are done.
    /// No owned threads: leaving the budget undisposed cannot leak a worker pool.</summary>
    public CpuScheduler CpuScheduler { get; }
    public long ReservedBytes { get { lock (_gate) return _reservedBytes; } }
    public long HighWaterBytes { get { lock (_gate) return _highWaterBytes; } }
    public int ActiveSessions { get { lock (_gate) return _activeSessions; } }

    public MemoryReservation Reserve(long bytes) => Reserve(bytes, false);
    /// <summary>Reserves a slot and its workspace in one transaction, releasing both with the returned token.</summary>
    public MemoryReservation ReserveSession(long workspaceBytes) => Reserve(workspaceBytes, true);

    private MemoryReservation Reserve(long bytes, bool session)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        lock (_gate)
        {
            CheckCapacity(bytes);
            if (session && _activeSessions >= SessionCapacity)
                throw new EngineException(EngineError.BudgetExceeded, "Shared session slot limit exceeded.", "sessions");
            // Allocate the token before changing counters so allocation failure leaves the budget untouched.
            MemoryReservation reservation = new(this, bytes, session);
            _reservedBytes = checked(_reservedBytes + bytes);
            if (session) _activeSessions = checked(_activeSessions + 1);
            _highWaterBytes = Math.Max(_highWaterBytes, _reservedBytes);
            return reservation;
        }
    }

    private void CheckCapacity(long bytes)
    {
        if (bytes > CapacityBytes - _reservedBytes)
            throw new EngineException(EngineError.BudgetExceeded,
                $"Shared controlled-byte budget exceeded (requested {bytes}, available {CapacityBytes - _reservedBytes}).", "memory");
    }

    internal long Bytes(MemoryReservation reservation) { lock (_gate) return reservation.Released ? 0 : reservation.Amount; }
    internal MemoryReservation Split(MemoryReservation reservation, long bytes)
    {
        lock (_gate)
        {
            if (reservation.Released || bytes < 0 || bytes > reservation.Amount) throw new InvalidOperationException("Invalid reservation transfer.");
            MemoryReservation transferred = new(this, bytes, false);
            reservation.Amount -= bytes;
            return transferred;
        }
    }

    internal void Resize(MemoryReservation reservation, long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        lock (_gate)
        {
            if (reservation.Released) throw new EngineException(EngineError.Disposed, "Reservation is disposed.", "memory");
            if (bytes > reservation.Amount) CheckCapacity(bytes - reservation.Amount);
            _reservedBytes = checked(_reservedBytes - reservation.Amount + bytes);
            reservation.Amount = bytes;
            _highWaterBytes = Math.Max(_highWaterBytes, _reservedBytes);
        }
    }

    internal void Release(MemoryReservation reservation)
    {
        lock (_gate)
        {
            if (reservation.Released) return;
            _reservedBytes = checked(_reservedBytes - reservation.Amount);
            if (reservation.Session) _activeSessions = checked(_activeSessions - 1);
            reservation.Released = true;
        }
    }
}

/// <summary>An exactly-once reservation. Deterministic disposal, rather than garbage collection, returns its allowance.</summary>
public sealed class MemoryReservation : IDisposable
{
    private readonly MemoryBudget _budget;
    internal MemoryReservation(MemoryBudget budget, long bytes, bool session) { _budget = budget; Amount = bytes; Session = session; }
    internal long Amount { get; set; }
    internal bool Released { get; set; }
    internal bool Session { get; }
    public long Bytes => _budget.Bytes(this);
    internal void Resize(long bytes) => _budget.Resize(this, bytes);
    internal MemoryReservation Split(long bytes) => _budget.Split(this, bytes);
    public void Dispose() => _budget.Release(this);
}
