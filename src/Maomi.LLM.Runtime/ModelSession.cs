using System.Buffers;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime;

/// <summary>Exclusive synchronous model session. Disposal closes admission and waits for an active operation.</summary>
public abstract class ModelSession : IDisposable
{
    private readonly ModelLease _lease;
    /// <summary>Transfers final release responsibility for an admitted lease to the base session.</summary>
    protected ModelSession(ModelLease lease)
    {
        ArgumentNullException.ThrowIfNull(lease);
        _lease = lease;
    }

    private readonly object _gate = new();
    private int _operationThread;
    private bool _closing;
    private bool _releaseStarted;
    private bool _releaseFinished;

    /// <summary>Enters one synchronous operation on the current thread; closed sessions and concurrent operations are rejected.</summary>
    protected void EnterOperation()
    {
        lock (_gate)
        {
            if (_closing) throw new EngineException(EngineError.Disposed, "Session is disposed or closing.", "session");
            if (_operationThread != 0) throw new EngineException(EngineError.SessionBusy, "Session already has an active operation.", "session");
            _operationThread = Environment.CurrentManagedThreadId;
        }
    }

    /// <summary>Exits on the same thread and completes any deferred same-thread disposal.</summary>
    protected void ExitOperation()
    {
        bool release;
        lock (_gate)
        {
            if (_operationThread != Environment.CurrentManagedThreadId) throw new InvalidOperationException("Operation must exit on its synchronous owner thread.");
            _operationThread = 0;
            release = _closing && !_releaseStarted;
            if (release) _releaseStarted = true;
            Monitor.PulseAll(_gate);
        }
        if (release) FinishRelease();
    }

    // Future arena-backed sessions use this inside EnterOperation/ExitOperation. Spans are
    // synchronous callback arguments and cannot be stored or handed to an asynchronous task.
    /// <summary>Borrows only this session's lease-owned arena while its operation gate is held by the current thread.</summary>
    protected void WithWorkspaceBytes<TArg>(WorkspaceArena workspace, int offset, int count,
        SpanAction<byte, TArg> action, TArg argument)
#if NET9_0_OR_GREATER
        where TArg : allows ref struct
#endif
    {
        CheckWorkspaceThread();
        _lease.WithWorkspaceBytes(workspace, offset, count, action, argument);
    }

#if NET8_0
    internal ModelLease.ReadScope HoldWorkspace(WorkspaceArena workspace, int offset, int count, out Span<byte> bytes)
    {
        CheckWorkspaceThread();
        var hold = _lease.Hold();
        try { bytes = workspace.GetOwnedSpan(_lease, offset, count); return hold; }
        catch { hold.Dispose(); throw; }
    }
#endif

    private void CheckWorkspaceThread()
    {
        lock (_gate)
        {
            if (_operationThread != Environment.CurrentManagedThreadId)
                throw new InvalidOperationException("Workspace borrowing requires the session operation gate.");
        }
    }

    /// <summary>Closes admission, waits for another thread's operation, and releases the lease exactly once. Same-thread disposal is deferred.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            _closing = true;
            // Only internal checkpoints can reenter on the operation thread. The finally performs release.
            if (_operationThread == Environment.CurrentManagedThreadId) return;
            while (_operationThread != 0) Monitor.Wait(_gate);
            if (_releaseStarted)
            {
                while (!_releaseFinished) Monitor.Wait(_gate);
                return;
            }
            _releaseStarted = true;
        }
        FinishRelease();
    }

    private void FinishRelease()
    {
        try { _lease.Dispose(); }
        finally
        {
            lock (_gate) { _releaseFinished = true; Monitor.PulseAll(_gate); }
        }
    }

}
