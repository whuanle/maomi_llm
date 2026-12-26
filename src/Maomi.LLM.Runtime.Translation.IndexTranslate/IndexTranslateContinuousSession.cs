using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

public static partial class IndexTranslateRuntime
{
    /// <summary>Opt into continuous batching of independent BF16 translations, with one to three slots.
    /// Allow 105 MiB of operation state and 512 KiB of input for three slots. Omitting options enables
    /// reuse of cleared linear states, up to one per slot. Explicit options are honored as supplied.</summary>
    public static IndexTranslateContinuousSession CreateIndexTranslateContinuousSession(this InferenceRuntime runtime,
        LoadedModel model, int maxBatchSize = 3, IndexTranslateTranslationSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (maxBatchSize is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(maxBatchSize));
        options ??= new() { ReuseLinearState = true, MaxRetainedLinearStates = maxBatchSize };
        return new(runtime, model, new IndexTranslateTranslationProgram(model, options), maxBatchSize);
    }
}

/// <summary>One independent translation. Transfer each item exactly once to a continuous session.</summary>
public sealed class IndexTranslateTranslationItem
{
    private int _claimed;
    internal readonly IndexTranslateTranslationRequest Request;
    internal readonly CancellationToken Token;
    internal readonly TaskCompletionSource<IndexTranslateTranslationResult> Reply =
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    public IndexTranslateTranslationItem(IndexTranslateTranslationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        Request = request;
        Token = cancellationToken;
    }

    /// <summary>Resolved after transfer, independently of other items. Cancellation is checked between fragments.</summary>
    public Task<IndexTranslateTranslationResult> Completion => Reply.Task;

    /// <summary>Largest number of rows decoded together for this item, or one for prefill only. Read after completion.</summary>
    public int PeakBatchSize { get; internal set; } = 1;

    internal void Claim()
    {
        if (Interlocked.Exchange(ref _claimed, 1) != 0)
            throw new InvalidOperationException("A translation item can be transferred only once.");
    }
}

/// <summary>Pulls from a caller-owned bounded queue. One drain may be active at a time.</summary>
public sealed class IndexTranslateContinuousSession : IAsyncDisposable
{
    private readonly object _gate = new();
    private readonly InferenceSession<Drain, bool> _session;
    private readonly int _retained, _slots;
    private TaskCompletionSource? _running;
    private bool _closed;

    internal IndexTranslateContinuousSession(InferenceRuntime runtime, LoadedModel model,
        IndexTranslateTranslationProgram program, int slots)
    {
        _retained = program.RetainedKvBlocks;
        _slots = slots;
        var continuous = new IndexTranslateTranslationProgram.ContinuousProgram(program, slots);
        _session = runtime.CreateSession(model, IndexTranslateRuntime.Adapter, continuous,
            new() { KvCacheLayout = new(6, 2, 256, continuous.Capacity, KvCacheElementType.Float32) });
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>Returns the number taken, including rejected or cancelled items.
    /// The worker invokes tryTake synchronously with a free slot. Return a fresh item or null immediately.
    /// A null is retried while rows remain active and ends the drain when idle. KV resets are automatic.</summary>
    /// <remarks>No item is taken before Core admission. A transferred item, including a deferred head,
    /// reaches a terminal state before this task finishes, even on failure. Earlier results remain valid.
    /// The caller owns all items still queued. Do not block or wait for this session inside tryTake.</remarks>
    public async Task<int> DrainAsync(Func<IndexTranslateTranslationItem?> tryTake, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tryTake);
        cancellationToken.ThrowIfCancellationRequested();
        var drain = new Drain(tryTake, _slots);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            if (_running != null) throw new EngineException(EngineError.SessionBusy, "Drain already active.", "session");
            _running = new(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        try
        {
            do
            {
                cancellationToken.ThrowIfCancellationRequested();
                _session.ResetSession(_retained);
                var result = await _session.Submit(drain, cancellationToken: cancellationToken).Completion.ConfigureAwait(false);
                if (result.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut)
                    throw new OperationCanceledException(result.Error?.Message, cancellationToken);
                if (result.Status != InferenceTaskStatus.Completed)
                    throw InferenceCompatibility.CreateException(result.Error);
            } while (drain.Pending != null);
            return drain.Taken;
        }
        catch (Exception error)
        {
            drain.Abort(error);
            throw;
        }
        finally
        {
            lock (_gate)
            {
                _running.SetResult();
                _running = null;
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        Task? running;
        ValueTask closing;
        lock (_gate)
        {
            closing = _session.DisposeAsync();
            _closed = true;
            running = _running?.Task;
        }
        try { await closing.ConfigureAwait(false); }
        finally { if (running != null) await running.ConfigureAwait(false); }
    }

    // Owned by one Core operation at a time. The pending head occupies a free slot
    // and survives a full KV window, including the gap before the next admission.
    internal sealed class Drain(Func<IndexTranslateTranslationItem?> tryTake, int slots)
    {
        internal readonly IndexTranslateTranslationItem?[] Items = new IndexTranslateTranslationItem?[slots];
        internal IndexTranslateTranslationItem? Pending;
        internal int Taken;

        internal IndexTranslateTranslationItem? Take()
        {
            if (Pending == null && tryTake() is { } item)
            {
                item.Claim();
                Pending = item;
                Taken = checked(Taken + 1);
            }
            return Pending;
        }

        internal void Abort(Exception error)
        {
            Finish(Pending);
            foreach (var item in Items) Finish(item);

            void Finish(IndexTranslateTranslationItem? item)
            {
                if (item == null) return;
                if (item.Token.IsCancellationRequested) item.Reply.TrySetCanceled(item.Token);
                else if (error is OperationCanceledException stopped) item.Reply.TrySetCanceled(stopped.CancellationToken);
                else item.Reply.TrySetException(error);
            }
        }
    }
}
