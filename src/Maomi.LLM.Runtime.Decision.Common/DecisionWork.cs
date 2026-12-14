using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision;

/// <summary>Immutable discriminated input; caller-owned snapshot is charged while Core retains it.</summary>
public sealed class DecisionWork
{
    private DecisionWork(DecisionRequest? request, string? text, bool special, int maximum)
    { Request = request; Text = text; AddSpecial = special; MaxTokens = maximum; InputBytes = request?.InputBytes ?? (256L + text!.Length * 2L); }
    public DecisionRequest? Request { get; }
    public string? Text { get; }
    public bool AddSpecial { get; }
    public int MaxTokens { get; }
    public long InputBytes { get; }
    /// <summary>Small tokenization stays lightweight; large text also admits bounded BPE queues/normalization state.</summary>
    public long TokenizerStateBytes => Math.Min(32L * 1024 * 1024, 2L * 1024 * 1024 + 256L * Math.Max(0, InputBytes - 4096));
    public static DecisionWork Run(DecisionRequest request)
    { ArgumentNullException.ThrowIfNull(request); return new(request, null, false, 512); }
    public static DecisionWork Tokenize(string text, bool addSpecialTokens = true, int maxTokens = 512)
    { DecisionText.Validate(text, 32768); if (maxTokens is < 1 or > 512) throw new ArgumentOutOfRangeException(nameof(maxTokens)); return new(null, text, addSpecialTokens, maxTokens); }
}
public sealed record DecisionTokenSequence(string Role, IReadOnlyList<int> Ids);
public sealed record DecisionLayout(IReadOnlyList<int> Ids, IReadOnlyList<int> Positions, IReadOnlyList<int> Segments,
    IReadOnlyList<IReadOnlyList<int>> Markers);
public sealed record DecisionOutput(DecisionResult? Result = null, IReadOnlyList<int>? Tokens = null,
    IReadOnlyList<DecisionTokenSequence>? Sequences = null, DecisionLayout? Layout = null, IReadOnlyList<string>? TruncatedFields = null);

/// <summary>Optional synchronous facade over exactly one Core session; waits are forbidden within a shared CPU permit.</summary>
public sealed class DecisionSession : IDisposable, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly CpuScheduler _cpu;
    private readonly bool _owned;
    public DecisionSession(LoadedModel model, ModelAdapter adapter, InferenceProgram<DecisionWork, DecisionOutput> program, InferenceRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(model); _cpu = model.CpuScheduler; _owned = runtime is null;
        _runtime = runtime ?? model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 1, MaxQueuedTasks = 0, MaxTerminalRecords = 0, MaxWorkspaceBytes = 8192 * 8065 * 4 });
        try { Session = _runtime.CreateSession(model, adapter, program); }
        catch { if (_owned) _runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    public InferenceSession<DecisionWork, DecisionOutput> Session { get; }
    public InferenceTask<DecisionOutput> Submit(DecisionWork work, InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => Session.Submit(work, options, cancellationToken);
    public DecisionResult Run(DecisionRequest request, CancellationToken cancellationToken = default)
        => Wait(DecisionWork.Run(request), cancellationToken).Result!;
    public int[] Tokenize(string text, bool addSpecialTokens = true, int maxTokens = 512, CancellationToken cancellationToken = default)
        => Wait(DecisionWork.Tokenize(text, addSpecialTokens, maxTokens), cancellationToken).Tokens!.ToArray();
    public DecisionResult Choose(string state, string instructions, IReadOnlyList<DecisionOption> options, CancellationToken cancellationToken = default)
        => Run(DecisionRequest.Choose(state, instructions, options), cancellationToken);
    public DecisionResult Score(string state, string instructions, IReadOnlyList<string> levels, CancellationToken cancellationToken = default)
        => Run(DecisionRequest.Score(state, instructions, levels), cancellationToken);
    public DecisionResult Noul(string state, string instructions, CancellationToken cancellationToken = default)
        => Run(DecisionRequest.Noul(state, instructions), cancellationToken);
    private DecisionOutput Wait(DecisionWork work, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (_cpu.IsExecutingOnCurrentThread) throw new InvalidOperationException("Exit the shared CPU callback before synchronously waiting for a decision task.");
        var result = Submit(work, cancellationToken: token).Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status == InferenceTaskStatus.Cancelled) throw new OperationCanceledException(result.Error?.Message, token);
        if (result.Status == InferenceTaskStatus.TimedOut) throw new TimeoutException(result.Error?.Message);
        throw InferenceCompatibility.CreateException(result.Error);
    }
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();
    public async ValueTask DisposeAsync()
    { try { await Session.DisposeAsync().ConfigureAwait(false); } finally { if (_owned) await _runtime.DisposeAsync().ConfigureAwait(false); } }
}
