using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

public enum EncoderTextRole { Raw, Query, Passage }
public sealed record EncoderOptions
{
    public EncoderTextRole Role { get; init; }
    public bool RejectTruncation { get; init; }
}
/// <summary>Optional synchronous diagnostic observer. Borrowed spans expire on callback return.
/// Callbacks run under the Core CPU permit, must cooperate with cancellation and must not join their task.</summary>
public interface IEncoderObserver
{
    void Tokens(ReadOnlySpan<int> ids, bool truncated);
    void Hidden(int layer, ReadOnlySpan<float> hidden, int tokens, int width);
}
public sealed class EncoderDefinition
{
    internal EncoderDefinition(string id, string family, string repository, string revision, string modelType,
        int hidden, int intermediate, int heads, int maxTokens, float epsilon, string configHash, string tokenizerHash,
        string weightHash, string schema)
    {
        Id=id; Family=family; Repository=repository; Revision=revision; ModelType=modelType; HiddenSize=hidden;
        IntermediateSize=intermediate; Heads=heads; MaxTokens=maxTokens; Epsilon=epsilon;
        ConfigHash=configHash; TokenizerHash=tokenizerHash; SourceWeightSha256=weightHash;
        Specs=schema.Split(';').Select(row => { var p=row.Split(':'); return new TensorSpec(p[0], p[1], p[2].Split(',').Select(int.Parse).ToArray()); }).ToArray();
    }
    public string Id { get; }
    public string Family { get; }
    public string Repository { get; }
    public string Revision { get; }
    public string ModelType { get; }
    public int HiddenSize { get; }
    public int IntermediateSize { get; }
    public int Heads { get; }
    public int Layers => 12;
    /// <summary>Qualified production bound, potentially smaller than the source model context.</summary>
    public int MaxTokens { get; }
    public string SourceWeightSha256 { get; }
    internal float Epsilon { get; }
    internal string ConfigHash { get; }
    internal string TokenizerHash { get; }
    internal TensorSpec[] Specs { get; }
}
internal sealed record TensorSpec(string Name, string Dtype, int[] Shape);

/// <summary>Optional synchronous facade owning exactly one Core runtime and session.</summary>
public sealed class EncoderSession : IEmbeddingSession, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly InferenceSession<string, EmbeddingResult> _session;
    private readonly CpuScheduler _scheduler;
    private EncoderSession(InferenceRuntime runtime, InferenceSession<string, EmbeddingResult> session, CpuScheduler scheduler)
    { _runtime=runtime; _session=session; _scheduler=scheduler; }
    public static EncoderSession Create(LoadedModel model, ModelAdapter adapter, EncoderProgram program)
    {
        var runtime=model.CreateInferenceRuntime(new() { WorkerCount=1, UseDedicatedWorkers=model.CpuScheduler.MaxConcurrency>1,
            MaxQueuedTasks=0, MaxSessions=1, MaxTerminalRecords=1,
            MaxWorkspaceBytes=program.WorkspaceBytes, MaxOperationStateBytes=program.OperationStateBytes, MaxRetainedInputBytes=24+65536*2 });
        try { return new(runtime,runtime.CreateSession(model,adapter,program),model.CpuScheduler); }
        catch { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    public InferenceSessionSnapshot Snapshot => _session.Snapshot;
    public EmbeddingResult Run(string input, CancellationToken cancellationToken=default)
    {
        EncoderTokenizer.ValidateInput(input,cancellationToken);
        if (_scheduler.IsExecutingOnCurrentThread) throw new InvalidOperationException("Blocking Run cannot join while holding the shared CPU permit.");
        var r=_session.Submit(input,cancellationToken:cancellationToken).Completion.GetAwaiter().GetResult();
        if(r.Status==InferenceTaskStatus.Completed) return r.Output!;
        if(r.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut) throw new OperationCanceledException(r.Error?.Message,cancellationToken);
        if(r.Error?.Code is {} code) throw new EngineException(code,r.Error.Message,"inference");
        if(r.Error?.Reason==InferenceFailureReason.ResourceLimit) throw new EngineException(EngineError.BudgetExceeded,r.Error.Message,"inference");
        throw new InvalidOperationException(r.Error?.Message??"Encoder task failed.");
    }
    public void Dispose()=>DisposeAsync().AsTask().GetAwaiter().GetResult();
    public ValueTask DisposeAsync()=>_runtime.DisposeAsync();
}
