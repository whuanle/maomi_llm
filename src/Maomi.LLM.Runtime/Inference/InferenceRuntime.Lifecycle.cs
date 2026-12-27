namespace Maomi.LLM.Runtime.Inference;

public sealed partial class InferenceRuntime
{
    private sealed class ReleaseScope(InferenceRuntime runtime, InferenceSession session, ReleaseScope? parent)
    {
        internal readonly InferenceRuntime Runtime = runtime;
        internal readonly InferenceSession Session = session;
        internal readonly ReleaseScope? Parent = parent;
        internal volatile bool Active = true;
    }
    private static readonly AsyncLocal<ReleaseScope?> Releasing = new();
    private static bool IsReleasing(InferenceSession session)
    {
        for (ReleaseScope? scope = Releasing.Value; scope is not null; scope = scope.Parent)
            if (scope.Active && ReferenceEquals(scope.Session, session)) return true;
        return false;
    }
    private bool IsReleasing()
    {
        for (ReleaseScope? scope = Releasing.Value; scope is not null; scope = scope.Parent)
            if (scope.Active && ReferenceEquals(scope.Runtime, this)) return true;
        return false;
    }
    internal void ResetSession(InferenceSession session, int retainedKvBlocks = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(retainedKvBlocks);
        lock (Gate)
        {
            ThrowIfClosing(); EnsureOpen(session);
            if (session.Writer is not null) throw new EngineException(EngineError.SessionBusy, "Cannot reset an active session.", "session");
            long revision = checked(session.Revision + 1); session.Cache?.Reset(retainedKvBlocks);
            session.Revision = revision; session.SequenceId = new(Guid.NewGuid()); session.NeedsContext = false; session.LastActivity = Clock.GetUtcNow();
        }
    }
    public void TrimIdleResources()
    {
        MaintainIdleResources();
        foreach (var scratch in _scratch) scratch.Dispose();
    }
    // Admission expires idle sessions/cache/records without discarding the reusable worker arenas.
    private void MaintainIdleResources()
    {
        List<InferenceSession>? close = null;
        lock (Gate)
        {
            ExpireTerminal(); DateTimeOffset now = Clock.GetUtcNow();
            foreach (var session in _sessions.Values)
            {
                if (session.Writer is not null || session.Closing) continue;
                TimeSpan idle = now - session.LastActivity;
                if (Expired(Options.IdleSessionTtl, idle)) { session.Closing = true; (close ??= []).Add(session); }
                else if (session.Cache is { } cache && !session.NeedsContext && Expired(Options.IdleCacheTtl, idle))
                { cache.Reset(); session.NeedsContext = true; }
            }
        }
        if (close is not null) foreach (var session in close) ReleaseSession(session);
    }
    private static bool Expired(TimeSpan ttl, TimeSpan elapsed) => ttl != Timeout.InfiniteTimeSpan && elapsed >= ttl;
    private void AddTerminal(InferenceTaskSnapshot snapshot)
    {
        ExpireTerminal();
        if (Options.MaxTerminalRecords == 0) return;
        while (_terminal.Count >= Options.MaxTerminalRecords) RemoveOldestTerminal();
        TerminalRecord record = new(snapshot, Clock.GetUtcNow()); _terminal.Add(snapshot.TaskId, record); _terminalOrder.AddLast(record);
    }
    private void ExpireTerminal()
    {
        DateTimeOffset now = Clock.GetUtcNow();
        while (_terminalOrder.First is { } first && Expired(Options.TerminalRecordTtl, now - first.Value.FinishedAt)) RemoveOldestTerminal();
    }
    private void RemoveOldestTerminal() { var record = _terminalOrder.First!.Value; _terminalOrder.RemoveFirst(); _terminal.Remove(record.Snapshot.TaskId); }
    internal ValueTask CloseSession(InferenceSession session)
    {
        if (IsReleasing(session)) throw new InvalidOperationException("Cannot dispose a session from its own resource-release callback.");
        if (Executing.Value is { Finished: false } current && current.Session == session) throw new InvalidOperationException("Cannot dispose a session from its own synchronous operation.");
        InferenceWork? writer;
        lock (Gate) { session.Closing = true; writer = session.Writer; }
        if (writer is not null) RequestCancellation(writer, InferenceFailureReason.Cancelled); else ReleaseSession(session);
        return new(session.Closed.Task);
    }
    private void ReleaseSession(InferenceSession session)
    {
        ReleaseScope scope;
        lock (Gate)
        {
            if (session.Released || session.Writer is not null) return;
            scope = new(this, session, Releasing.Value);
            // Claim physical release once, but remain visible to runtime shutdown until it has actually finished.
            session.Released = true;
        }
        Exception? failure = null;
        ReleaseScope? previous = Releasing.Value; Releasing.Value = scope;
        try
        {
            try { session.Cache?.Dispose(); }
            catch (Exception error) { failure = error; }
            finally
            {
                try { session.Lease?.Dispose(); }
                catch (Exception error) { failure ??= error; }
                finally { session.Allowance.Dispose(); }
            }
        }
        finally { scope.Active = false; Releasing.Value = previous; }
        lock (Gate)
        {
            session.Cache = null; session.Lease = null; _sessions.Remove(session.SessionId);
            if (failure is null) session.Closed.TrySetResult(); else session.Closed.TrySetException(failure);
        }
    }
    public ValueTask DisposeAsync()
    {
        if (IsReleasing()) throw new InvalidOperationException("Cannot dispose runtime from its resource-release callback.");
        if (Executing.Value is { Finished: false } current && current.Runtime == this) throw new InvalidOperationException("Cannot dispose runtime from its synchronous operation.");
        lock (Gate)
        {
            // Start outside Gate, using a shared TCS to make simultaneous disposers join the same drain.
            if (_disposeTask is not null) return new(_disposeTask);
            _closing = true; TaskCompletionSource completion = new(TaskCreationOptions.RunContinuationsAsynchronously); _disposeTask = completion.Task;
            return new(BeginDispose(completion));
        }
    }
    private async Task BeginDispose(TaskCompletionSource completion)
    {
        // Leave the disposal lock without posting back to a synchronous caller's context.
        await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
        Exception? failure = null;
        try
        {
            InferenceSession[] sessions;
            lock (Gate) sessions = _sessions.Values.ToArray();
            // Close every admission and signal every writer before joining any one of them.
            foreach (var session in sessions)
            {
                InferenceWork? writer;
                lock (Gate) { session.Closing = true; writer = session.Writer; }
                if (writer is not null) RequestCancellation(writer, InferenceFailureReason.Cancelled); else ReleaseSession(session);
            }
            foreach (var session in sessions) { try { await session.Closed.Task.ConfigureAwait(false); } catch (Exception error) { failure ??= error; } }
            for (int i = 0; i < _workers.Length; i++) SignalWorker();
            await Task.WhenAll(_workers).ConfigureAwait(false);
            lock (Gate)
            {
                if (_callerTasks > 0)
                    _callerDrain = new(TaskCreationOptions.RunContinuationsAsynchronously);
            }
            if (_callerDrain is not null) await _callerDrain.Task.ConfigureAwait(false);
        }
        catch (Exception error) { failure ??= error; }
        finally
        {
            foreach (var scratch in _scratch) scratch.Dispose();
            lock (Gate)
            {
                _terminal.Clear(); _terminalOrder.Clear(); _ready.Clear();
                _terminal.TrimExcess(); _tasks.TrimExcess(); _sessions.TrimExcess();
            }
            _wake.Dispose(); _metadata.Dispose();
        }
        if (failure is null) completion.TrySetResult(); else completion.TrySetException(failure);
        await completion.Task.ConfigureAwait(false);
    }
}
