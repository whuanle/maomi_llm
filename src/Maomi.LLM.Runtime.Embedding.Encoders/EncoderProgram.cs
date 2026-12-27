using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

/// <summary>Cooperative native encoder operation under Core admission; not a generic graph interpreter.</summary>
public class EncoderProgram : InferenceProgram<string,EmbeddingResult>
{
    private readonly ModelInstanceId _modelId;
    private readonly CpuKernelDispatch _kernels;
    private readonly CpuScheduler _scheduler;
    private readonly EncoderOptions _options;
    private readonly IEncoderObserver? _observer;
    public EncoderDefinition Definition { get; }
    protected EncoderProgram(LoadedModel model,string family,EncoderOptions? options,IEncoderObserver? observer)
    {
        ArgumentNullException.ThrowIfNull(model);
        if(model.Descriptor.ValidatedProfile is not EncoderProfile profile||profile.Definition.Family!=family)
            throw new EngineException(EngineError.UnsupportedProfile,"Loaded model belongs to another encoder family.","profile");
        _options=options??new();if(!Enum.IsDefined(_options.Role))throw new ArgumentOutOfRangeException(nameof(options));
        _scheduler=model.CpuScheduler;_modelId=model.InstanceId;_kernels=model.Kernels;_observer=observer;Definition=profile.Definition;
        _fusedGelu = Definition.ModelType == "bert" && _kernels.UsesFp32Fma &&
            Definition.IntermediateSize == 1536 && profile.Layers.All(layer => layer.Up.Bias >= 0);
        _fullPlan = _fusedGelu ? EncoderBuffers.Plan(Definition, fusedGelu: true) : profile.Plan;
        if (family == "multilinguale5") _shortPlan = EncoderBuffers.Plan(Definition, 128, _fusedGelu);
    }
    private readonly bool _fusedGelu;
    private readonly ExecutionPlan _fullPlan;
    private readonly ExecutionPlan? _shortPlan;

    private ExecutionPlan SelectPlan(string input)
    {
        ArgumentNullException.ThrowIfNull(input);
        // The frozen E5 normalizer preserves printable ASCII. Exclude the
        // start of added tokens, so there is at most one initial metaspace.
        // Each Unigram piece consumes at least one character, plus CLS/SEP.
        if (_shortPlan is null) return _fullPlan;
        // Oversized input fails ValidateInput before borrowing any workspace.
        if (input.Length > 65536) return _shortPlan;
        if (input.Length > 128 - Prefix.Length - 3) return _fullPlan;
        foreach (char c in input)
            if (c is < ' ' or > '~' or '<') return _fullPlan;
        return _shortPlan;
    }

    public override int GetWorkspaceBytes(string input) => SelectPlan(input).PeakWorkspaceBytes;
    public override int WorkspaceBytes => _fullPlan.PeakWorkspaceBytes;
    public override long OperationStateBytes=>32*1024*1024;
    public override long GetInputBytes(string input){ArgumentNullException.ThrowIfNull(input);return checked(24L+input.Length*2L);}
    public override InferenceOperation<EmbeddingResult> CreateOperation(string input){ArgumentNullException.ThrowIfNull(input);return new Operation(this,input);}
    private string Prefix => (Definition.Family,_options.Role) switch
        {
            ("multilinguale5",EncoderTextRole.Query)=>"query: ",("multilinguale5",EncoderTextRole.Passage)=>"passage: ",
            ("nomic",EncoderTextRole.Query)=>"search_query: ",("nomic",EncoderTextRole.Passage)=>"search_document: ",_=>""
        };
    private string Render(string input,CancellationToken ct)
    {
        EncoderTokenizer.ValidateInput(input,ct);
        return Prefix.Length == 0 ? input : Prefix + input;
    }
    internal sealed class Operation(EncoderProgram program,string input):InferenceOperation<EmbeddingResult>
    {
        public override InferenceStep<EmbeddingResult> ExecuteStep(InferenceContext context,CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if(context.ModelInstanceId!=program._modelId||context.HasCache||context.Profile is not EncoderProfile)
                throw new EngineException(EngineError.UnsupportedProfile,"Encoder program requires its model instance and no KV.","inference");
            string text=program.Render(input,cancellationToken);EmbeddingResult? result=null;
            var run=new Run(context,program,program.SelectPlan(input),text,cancellationToken,ref result);
            context.WithConstants(static (EncoderConstants c, Run s)=>s.Context.WithWorkspace(0,s.Plan.PeakWorkspaceBytes,static(bytes,nested)=>
            {
                var s=nested.Run;var c=nested.Constants;
                Span<int> ids=MemoryMarshal.Cast<byte,int>(bytes.Slice(s.Plan.Buffers[16].Offset,s.Program.Definition.MaxTokens*4));
                int n=c.Tokenizer.Encode(s.Input,ids,s.Program._options.RejectTruncation,out bool truncated,s.Ct);
                s.Program._observer?.Tokens(ids[..n],truncated);
                // Programs may serve concurrent sessions. Only this operation owns the dispatcher.
                var projection = new EncoderProjection(s.Program._scheduler, s.Program._kernels);
                EncoderMath math=new(s.Context,s.Program._kernels,bytes,s.Plan,s.Ct,projection,c.Panels);
                math.Forward(ids[..n],s.Program._observer, s.Program._fusedGelu);
                var output=new EmbeddingResult(math.Buffer(17,s.Program.Definition.HiddenSize),n,truncated);
                s.Ct.ThrowIfCancellationRequested();s.Result=output;
            },new Nested(c,s)),run);
            return InferenceStep<EmbeddingResult>.Complete(result??throw new InvalidOperationException("Missing encoder result."));
        }
    }
    internal readonly ref struct Run(InferenceContext context,EncoderProgram program,ExecutionPlan plan,string input,CancellationToken ct,ref EmbeddingResult? result)
    {internal readonly ExecutionPlan Plan=plan;internal readonly InferenceContext Context=context;internal readonly EncoderProgram Program=program;internal readonly string Input=input;internal readonly CancellationToken Ct=ct;internal readonly ref EmbeddingResult? Result=ref result;}
    internal readonly ref struct Nested(EncoderConstants constants,Run run)
    {internal readonly EncoderConstants Constants=constants;internal readonly Run Run=run;}
}
