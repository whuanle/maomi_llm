using System.Buffers;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime;

/// <summary>A validated model and read-only mapping. Disposal closes admission immediately; existing leases delay reclamation.</summary>
public sealed class LoadedModel : IDisposable
{
    // Policy allowance for stream, MMF/view/safe handles, owner, reservation and synchronization headers.
    internal const long ControlledOverheadBytes = 4096;
    private readonly object _gate = new();
    private readonly WeightMapping _mapping;
    private readonly MemoryReservation _resident;
    private readonly MemoryBudget _budget;
    private readonly LoadedModelConstants _constants;
    private bool _closing;
    private bool _reclaimed;
    private int _leases;
    private int _mappingDisposeCount;

    internal LoadedModel(ModelDescriptor descriptor, WeightMapping mapping, MemoryReservation resident, MemoryBudget budget, CpuKernelDispatch kernels,
        LoadedModelConstants constants)
    {
        if (descriptor.ValidatedProfile is null) throw new ArgumentException("A validated profile is required.", nameof(descriptor));
        Descriptor = descriptor; _mapping = mapping; _resident = resident; _budget = budget; _constants = constants;
        ControlledBytes = resident.Bytes;
        Kernels = kernels;
    }

    public ModelDescriptor Descriptor { get; }
    public Inference.ModelInstanceId InstanceId { get; } = new(Guid.NewGuid());
    public CpuKernelDispatch Kernels { get; }
    public CpuScheduler CpuScheduler => _budget.CpuScheduler;
    /// <summary>Creates caller-owned orchestration using this model's original shared budget and CPU scheduler.</summary>
    public Inference.InferenceRuntime CreateInferenceRuntime(Inference.InferenceRuntimeOptions options, TimeProvider? timeProvider = null)
        => new(_budget, options, timeProvider);
    public long ControlledBytes { get; }
    /// <summary>Whole-file virtual view length, including directory and padding. OS page/commit/RSS costs are separate.</summary>
    public long MappedFileBytes => _mapping.MappedFileBytes;
    internal int MappingDisposeCount => Volatile.Read(ref _mappingDisposeCount);

    internal InferenceModelLease AcquireInferenceLease(MemoryBudget budget, ModelAdapter adapter)
    {
        if (!ReferenceEquals(_budget, budget)) throw new ArgumentException("Model and runtime must share the same MemoryBudget.", nameof(budget));
        if (!ReferenceEquals(Descriptor.Adapter, adapter))
            throw new EngineException(EngineError.UnsupportedProfile, "The loaded model belongs to another adapter.", "maomi.profile");
        lock (_gate)
        {
            if (_closing) throw new EngineException(EngineError.ModelClosing, "Model is closing.", "model");
            MemoryReservation reservation = _budget.ReserveSession(0);
            try { InferenceModelLease lease = new(this, reservation, _constants); _leases = checked(_leases + 1); return lease; }
            catch { reservation.Dispose(); throw; }
        }
    }

    /// <summary>Validates exact adapter identity before admitting any session resources.</summary>
    public ModelLease<TProfile,TConstants> AcquireSessionLease<TProfile,TConstants>(ModelAdapter<TProfile,TConstants> adapter)
        where TProfile : ValidatedModelProfile where TConstants : LoadedModelConstants
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (!ReferenceEquals(Descriptor.Adapter,adapter) || Descriptor.ValidatedProfile is not TProfile profile || _constants is not TConstants)
            throw new EngineException(EngineError.UnsupportedProfile,"The loaded model belongs to another adapter.","maomi.profile");
        lock (_gate)
        {
            if (_closing) throw new EngineException(EngineError.ModelClosing, "Model is closing; new leases are refused.", "model");
            MemoryReservation reservation = _budget.ReserveSession(checked((long)Descriptor.ValidatedProfile!.SessionWorkspaceBytes));
            try
            {
                ModelLease<TProfile,TConstants> lease = new(this, reservation, profile, (TConstants)_constants);
                _leases = checked(_leases + 1);
                return lease;
            }
            catch { reservation.Dispose(); throw; }
        }
    }

    internal void WithTensorBytes<TArg>(int tensorIndex, long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        _mapping.WithBytes(TensorOffset(tensorIndex, offset, count), count, action, argument);
    }

#if NET8_0
    internal WeightMapping.ReadScope BorrowTensor(int tensorIndex, long offset, int count)
    {
        return _mapping.Borrow(TensorOffset(tensorIndex, offset, count), count);
    }
#endif

    private long TensorOffset(int tensorIndex, long offset, int count)
    {
        var bindings = Descriptor.ValidatedProfile!.Tensors;
        if ((uint)tensorIndex >= (uint)bindings.Count) throw new ArgumentOutOfRangeException(nameof(tensorIndex));
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        var tensor = bindings[tensorIndex];
        long length = checked((long)tensor.ByteLength!.Value);
        if (offset > length || count > length - offset) throw new ArgumentOutOfRangeException(nameof(count));
        return checked((long)checked(Descriptor.Document!.DataOffset + tensor.RelativeOffset) + offset);
    }

    internal void ReleaseLease()
    {
        bool reclaim;
        lock (_gate) { _leases = checked(_leases - 1); reclaim = TryReclaim(); }
        if (reclaim) Reclaim();
    }

    public void Dispose()
    {
        bool reclaim;
        lock (_gate) { _closing = true; reclaim = TryReclaim(); }
        if (reclaim) Reclaim();
    }

    private bool TryReclaim()
    {
        if (!_closing || _leases != 0 || _reclaimed) return false;
        _reclaimed = true;
        return true;
    }

    private void Reclaim()
    {
        try { _constants.Dispose(); }
        finally { try { _mapping.Dispose(); Interlocked.Increment(ref _mappingDisposeCount); }
            finally { _resident.Dispose(); } }
    }
}


