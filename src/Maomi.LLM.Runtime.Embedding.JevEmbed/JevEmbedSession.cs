using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

/// <summary>Exclusive synchronous, unpadded and stateless JevEmbed inference. No KV cache or automatic prompt.</summary>
public sealed class JevEmbedSession : ModelSession, IEmbeddingSession
{
    private readonly LoadedModel _model;
    private readonly ModelLease<JevEmbedProfile,JevEmbedConstants> _lease;
    private readonly WorkspaceArena _workspace;
    private readonly JevEmbedModel _math;
    private readonly EmbeddingSessionOptions _options;
    private readonly IJevEmbedTrace? _trace;
    private JevEmbedSession(LoadedModel model,ModelLease<JevEmbedProfile,JevEmbedConstants> lease,EmbeddingSessionOptions options,IJevEmbedTrace? trace,CancellationToken ct) : base(lease)
    {
        _model=model; _lease=lease; _options=options; _trace=trace; ct.ThrowIfCancellationRequested();
        _workspace=lease.CreateWorkspace(lease.Profile.Buffers.CapacityBytes,64,ct); _math=new(model,lease); ct.ThrowIfCancellationRequested();
    }
    internal static JevEmbedSession Create(LoadedModel model,EmbeddingSessionOptions? options=null,IJevEmbedTrace? trace=null,CancellationToken constructionToken=default)
    {
        ArgumentNullException.ThrowIfNull(model);
        var adapter=model.Descriptor.Architecture switch { "maomijevqwen2" => JevEmbedRuntime.Qwen2,"maomijevqwen3" => JevEmbedRuntime.Qwen3,_ => throw new EngineException(EngineError.UnsupportedProfile,"The loaded model is not a supported JevEmbed profile.","maomi.profile") };
        var lease=model.AcquireSessionLease(adapter);
        try { return new(model,lease,options ?? new(),trace,constructionToken); } catch { lease.Dispose(); throw; }
    }
    public EmbeddingResult Run(string input,CancellationToken cancellationToken=default)
    {
        EnterOperation();
        try
        {
            ArgumentNullException.ThrowIfNull(input); cancellationToken.ThrowIfCancellationRequested(); EmbeddingResult? result=null;
            RunState state=new(this,input,cancellationToken,ref result);
            _model.CpuScheduler.Execute(state,static (s,_) => s.Session.Compute(s),cancellationToken);
            return result ?? throw new InvalidOperationException("Inference did not publish a result.");
        }
        finally { ExitOperation(); }
    }
    private void Compute(RunState state) => _lease.WithConstants(static (constants,s) =>
        s.Session.WithWorkspaceBytes(s.Session._workspace,0,constants.Buffers.CapacityBytes,static (bytes,borrow) =>
        {
            var session=borrow.State.Session; var constants=borrow.Constants; var run=borrow.State;
            Span<int> ids=constants.Buffers.Tokens(bytes);
            int count=constants.Tokenizer.Encode(run.Input,ids,session._options.RejectTruncation,out bool truncated,out int original,run.Ct);
            session._trace?.Tokens(ids[..count],truncated,original);
            session._math.Forward(bytes,ids[..count],constants.Buffers,session._trace,run.Ct);
            var result=new EmbeddingResult(constants.Buffers.Float(bytes,JevEmbedBuffers.Slot.Pooled,session._lease.Profile.Spec.Hidden),count,truncated);
            session._trace?.BeforePublish(); run.Ct.ThrowIfCancellationRequested(); run.Result=result;
        },new ConstantState(constants,s)),state);
    internal readonly ref struct ConstantState(JevEmbedConstants constants,RunState state) { internal readonly JevEmbedConstants Constants=constants; internal readonly RunState State=state; }
    internal ref struct RunState(JevEmbedSession session,string input,CancellationToken ct,ref EmbeddingResult? result)
    { internal JevEmbedSession Session=session; internal string Input=input; internal CancellationToken Ct=ct; internal ref EmbeddingResult? Result=ref result; }
}

// Synchronous borrowed spans, only visible to this package's independent test harness.
internal interface IJevEmbedTrace
{
    void Tokens(ReadOnlySpan<int> ids,bool truncated,int originalTotal);
    void Hidden(int index,ReadOnlySpan<float> hidden);
    void BeforePublish() { }
}
