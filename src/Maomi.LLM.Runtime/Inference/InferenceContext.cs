using System.Buffers;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Inference;

/// <summary>A synchronous, thread-confined borrow, expired as soon as ExecuteStep returns.</summary>
public readonly ref struct InferenceContext
{
    private readonly InferenceScope _scope;
    internal InferenceContext(InferenceScope scope) => _scope = scope;
    public InferenceTaskId TaskId { get { _scope.Check(); return _scope.Work.TaskId; } }
    public InferenceSessionId SessionId { get { _scope.Check(); return _scope.Work.SessionId; } }
    public InferenceSequenceId SequenceId { get { _scope.Check(); return _scope.Work.SequenceId; } }
    public ModelInstanceId ModelInstanceId { get { _scope.Check(); return _scope.Work.ModelInstanceId; } }
    public ValidatedModelProfile Profile { get { _scope.Check(); return _scope.Session.Model.Descriptor.ValidatedProfile!; } }
    public CpuKernelDispatch Kernels { get { _scope.Check(); return _scope.Session.Model.Kernels; } }
    public CancellationToken CancellationToken { get { _scope.Check(); return _scope.Work.Stop.Token; } }
    public bool HasCache { get { _scope.Check(); return _scope.Work.Transaction is not null; } }
    public InferenceCache Cache { get { _scope.Check(); if (!HasCache) throw new InvalidOperationException("Session has no KV layout."); return new(_scope); } }
    public void WithTensorBytes<TArg>(int tensorIndex, long offset, int count, ReadOnlySpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    { _scope.Check(); _scope.Session.Lease!.WithTensorBytes(tensorIndex, offset, count, action, argument); }
    public void WithConstants<TConstants, TArg>(ModelConstantsAction<TConstants, TArg> action, TArg argument)
        where TConstants : LoadedModelConstants
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    { _scope.Check(); _scope.Session.Lease!.WithConstants(action, argument); }
    public void WithWorkspace<TArg>(int offset, int count, SpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        _scope.Check(); ArgumentNullException.ThrowIfNull(action);
        action(WorkspaceBytes(offset, count), argument);
    }

#if NET8_0
    internal ModelLease.ReadScope HoldConstants<T>(out T value) where T : LoadedModelConstants
    {
        _scope.Check();
        return _scope.Session.Lease!.HoldConstants(out value);
    }

    internal ModelLease.TensorRead BorrowTensor(int slot, long offset, int count)
    {
        _scope.Check();
        return _scope.Session.Lease!.BorrowTensor(slot, offset, count);
    }

    internal Span<byte> BorrowWorkspace(int offset, int count)
    {
        _scope.Check();
        return WorkspaceBytes(offset, count);
    }
#endif
    private Span<byte> WorkspaceBytes(int offset, int count)
    {
        if (offset < 0 || count < 0 || offset > _scope.Work.WorkspaceBytes || count > _scope.Work.WorkspaceBytes - offset) throw new ArgumentOutOfRangeException(nameof(offset));
        return _scope.Workspace.AsSpan(offset, count);
    }
}

/// <summary>Transaction capability without commit, disposal or raw storage access. Core alone commits a successful task.</summary>
public readonly ref struct InferenceCache
{
    private readonly InferenceScope _scope;
    internal InferenceCache(InferenceScope scope) => _scope = scope;
    private KvCacheTransaction Transaction { get { _scope.Check(); return _scope.Work.Transaction!; } }
    public int BaseTokenCount => Transaction.BaseTokenCount;
    public int ValidTokenCount => Transaction.ValidTokenCount;
    public void EnsureCapacity(int tokenCount) => Transaction.EnsureCapacity(tokenCount);
    public void WriteKeys(int layer, int tokenOffset, ReadOnlySpan<byte> source) => Transaction.WriteKeys(layer, tokenOffset, source);
    public void WriteValues(int layer, int tokenOffset, ReadOnlySpan<byte> source) => Transaction.WriteValues(layer, tokenOffset, source);
    public void ReadKeys(int layer, int tokenOffset, Span<byte> destination) => Transaction.ReadKeys(layer, tokenOffset, destination);
    public void ReadValues(int layer, int tokenOffset, Span<byte> destination) => Transaction.ReadValues(layer, tokenOffset, destination);
    public void WriteTokenIds(int offset, ReadOnlySpan<int> source) => Transaction.WriteTokenIds(offset, source);
    public void ReadTokenIds(int offset, Span<int> destination) => Transaction.ReadTokenIds(offset, destination);
    public void AdvanceTo(int tokenCount) => Transaction.AdvanceTo(tokenCount);
}

internal sealed class InferenceScope(InferenceWork work, InferenceSession session, byte[] workspace)
{
    internal readonly InferenceWork Work = work;
    internal readonly InferenceSession Session = session;
    internal readonly byte[] Workspace = workspace;
    private readonly int _thread = Environment.CurrentManagedThreadId;
    internal bool Active = true;
    internal void Check()
    {
        if (!Active || Environment.CurrentManagedThreadId != _thread) throw new InvalidOperationException("Inference context is expired or used from another thread.");
    }
}
