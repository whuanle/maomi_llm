using System.Collections;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

public sealed record IndexTranslateTranslationRequest(string Source, string? SourceLanguage = "en", string TargetLanguage = "zh");

public sealed record IndexTranslateTranslationSessionOptions
{
    /// <summary>Maximum workers per projection or attention prefill, including the caller.
    /// Linear attention head parallelism is capped at four. Set 1 to disable intra-request parallelism.
    /// The model's shared CPU budget remains authoritative.</summary>
    public int MaxProjectionThreads { get; init; } = 4;
    /// <summary>Opt into borrowing and returning cleared linear state arrays on this loaded model.</summary>
    public bool ReuseLinearState { get; init; }
    /// <summary>When reuse is enabled, return a pair only if fewer than this many pairs
    /// are already idle. Range 1..4, each up to 20 MiB within the model allowance.
    /// Shared across sessions. A lower limit does not evict another session's entries.</summary>
    public int MaxRetainedLinearStates { get; init; } = 1;
    /// <summary>Maximum number of already charged, zeroed 16-token KV blocks to keep
    /// at a family session reset. Zero releases all blocks.</summary>
    public int RetainedKvBlocks { get; init; }
    public int MaxNewTokens { get; init; } = IndexTranslateProfile.MaximumNewTokens;
}

/// <summary>Owns all output, including both token lists, after the task, session and model are disposed.</summary>
public sealed record IndexTranslateTranslationResult
{
    internal IndexTranslateTranslationResult(string text, List<int> tokens, int sourceTokenCount, int inputTokenCount, bool reachedTokenLimit, int cacheCount)
    {
        Text = text;
        int[] allIds = tokens.ToArray();
        TokenIds = new TokenSnapshot(allIds, 0);
        GeneratedTokenIds = new TokenSnapshot(allIds, inputTokenCount);
        SourceTokenCount = sourceTokenCount; InputTokenCount = inputTokenCount; CacheCount = cacheCount;
        ReachedTokenLimit = reachedTokenLimit;
    }
    public string Text { get; }
    public IReadOnlyList<int> TokenIds { get; }
    public IReadOnlyList<int> AllTokenIds => TokenIds;
    public IReadOnlyList<int> GeneratedTokenIds { get; }
    public int SourceTokenCount { get; }
    public int InputTokenCount { get; }
    public int CacheCount { get; }
    public int GeneratedTokenCount => GeneratedTokenIds.Count;
    public bool ReachedTokenLimit { get; }
    public bool ForcedEos => ReachedTokenLimit;

    // Both ranges share a private, owned copy. Exposing only IReadOnlyList avoids the
    // ICollection.SyncRoot backing-array escape of an array-backed ReadOnlyCollection.
    private sealed class TokenSnapshot(int[] ids, int offset) : IReadOnlyList<int>
    {
        public int Count => ids.Length - offset;
        public int this[int index] => (uint)index < (uint)Count
            ? ids[offset + index] : throw new ArgumentOutOfRangeException(nameof(index));

        public IEnumerator<int> GetEnumerator()
        {
            for (int i = offset; i < ids.Length; i++) yield return ids[i];
        }
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}

/// <summary>Synchronous convenience facade owning one bounded runtime and one translation session.</summary>
public sealed class IndexTranslateTranslationSession : IDisposable, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly IndexTranslateTranslationInferenceSession _session;
    private readonly CpuScheduler _scheduler;

    private IndexTranslateTranslationSession(InferenceRuntime runtime, IndexTranslateTranslationInferenceSession session, CpuScheduler scheduler)
        => (_runtime, _session, _scheduler) = (runtime, session, scheduler);

    internal static IndexTranslateTranslationSession Create(LoadedModel model, IndexTranslateTranslationSessionOptions options, IIndexTranslateTrace? trace = null)
    {
        var program = new IndexTranslateTranslationProgram(model, options, trace);
        var runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = 1, MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 1,
            MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes
        });
        try { return new(runtime, new(runtime, model, program, null), model.CpuScheduler); }
        catch { BeginShutdown(runtime).AsTask().GetAwaiter().GetResult(); throw; }
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    public IndexTranslateTranslationResult Run(IndexTranslateTranslationRequest request, CancellationToken cancellationToken = default)
    {
        GuardSynchronousWait();
        cancellationToken.ThrowIfCancellationRequested();
        var task = _session.Submit(request, cancellationToken: cancellationToken);
        var result = task.Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut)
            throw new OperationCanceledException(result.Error?.Message, cancellationToken);
        throw InferenceCompatibility.CreateException(result.Error);
    }

    private void GuardSynchronousWait()
    {
        if (_scheduler.IsExecutingOnCurrentThread)
            throw new InvalidOperationException("A synchronous translation wait requires releasing the CPU permit.");
    }

    public void Dispose()
    {
        GuardSynchronousWait();
        DisposeAsync().AsTask().GetAwaiter().GetResult();
    }
    public ValueTask DisposeAsync() => BeginShutdown(_runtime);

    private static ValueTask BeginShutdown(InferenceRuntime runtime)
    {
        if (TaskScheduler.Current == TaskScheduler.Default)
            return StartOnDefaultScheduler(runtime);

        // Core closes admission synchronously, then yields before draining. Start that call
        // on the default scheduler so a blocking caller can never own its continuation.
        // Join only initiation here. The returned ValueTask represents the actual drain.
        // StartNew flows ExecutionContext, including Core's own-operation shutdown guards.
        return Task.Factory.StartNew(() => StartOnDefaultScheduler(runtime), CancellationToken.None,
            TaskCreationOptions.DenyChildAttach, TaskScheduler.Default).GetAwaiter().GetResult();
    }

    private static ValueTask StartOnDefaultScheduler(InferenceRuntime runtime)
    {
        var caller = SynchronizationContext.Current;
        if (caller is null) return runtime.DisposeAsync();

        // Even a default-scheduler task can inline on the waiting pool thread. Clear only
        // its synchronization context during Core's synchronous initiation and first yield.
        SynchronizationContext.SetSynchronizationContext(null);
        try { return runtime.DisposeAsync(); }
        finally { SynchronizationContext.SetSynchronizationContext(caller); }
    }
}
