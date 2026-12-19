using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

/// <summary>Core-managed, single-step recognition for the frozen maomi.ppocrv4.rec.f32.v1 profile.
/// Uses the fixed Paddle graph and the model's CPU mode.</summary>
public sealed class PpOcrV4RecProgram : InferenceProgram<PpOcrV4ImageSnapshot, OcrRecResult>
{
    // Frozen graph payload + bounded resized BGR bytes. All activations die before ExecuteStep returns.
    public override int WorkspaceBytes => 3440640 + FixedGraphPlanProfile.RecognitionScratchBytes;
    // Bounded CTC result construction (4096) plus operation/executor/temporary owner overhead (1024).
    public override long OperationStateBytes => (long)FixedGraphPlanProfile.RecognitionResultAllowanceBytes + 1024;
    private readonly IOcrRecTrace? _trace;
    private readonly IOcrRecCheckpoint? _checkpoint;

    public PpOcrV4RecProgram() { }
    internal PpOcrV4RecProgram(IOcrRecTrace? trace, IOcrRecCheckpoint? checkpoint = null)
    { _trace = trace; _checkpoint = checkpoint; }

    public override long GetInputBytes(PpOcrV4ImageSnapshot input)
    { ArgumentNullException.ThrowIfNull(input); return input.RetainedBytes; }

    public override InferenceOperation<OcrRecResult> CreateOperation(PpOcrV4ImageSnapshot input)
    { ArgumentNullException.ThrowIfNull(input); return new Operation(input, _trace, _checkpoint, WorkspaceBytes); }
    public override void ReleaseInput(PpOcrV4ImageSnapshot input) => input.Release();

    internal sealed class Operation(PpOcrV4ImageSnapshot input, IOcrRecTrace? trace,
        IOcrRecCheckpoint? checkpoint, int workspaceBytes) : InferenceOperation<OcrRecResult>
    {
        public override InferenceStep<OcrRecResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.Profile is not FixedGraphPlanProfile { Profile: FixedGraphPlanProfile.Rec })
                throw new EngineException(EngineError.UnsupportedProfile, "PP-OCRv4 recognition profile required.", "profile");
            if (context.HasCache) throw new ArgumentException("PP-OCRv4 recognition does not use KV cache.");
            OcrRecResult? result = null;
            context.WithConstants(static (FixedGraphConstants constants, RunState state) =>
            {
                state.Context.WithWorkspace(0, state.Operation.WorkspaceBytes, static (bytes, s) =>
                {
                    var operation = s.State.Operation;
                    // Observers read the original NCHW graph without a transpose buffer.
                    var region = operation.Trace is null && operation.Checkpoint is null ? s.Constants.Region : null;
                    var executor = new FixedGraphExecutor(s.Constants.Graph, s.State.Context.Kernels, region: region);
                    int graphBytes = s.Constants.Graph.Plan.PeakWorkspaceBytes;
                    var graph = bytes[..graphBytes];
                    var image = operation.Input.View;
                    ImagePreprocessor.Recognition(in image, bytes[graphBytes..], executor.Input(graph), s.State.Ct, operation.Checkpoint);
                    operation.Trace?.Input(executor.Input(graph));
                    operation.Checkpoint?.Visit(OcrRecCheckpoint.AfterPreprocess);
                    s.State.Ct.ThrowIfCancellationRequested();
                    if (operation.Trace is null && operation.Checkpoint is null && s.Constants.Projection is { } projection)
                    {
                        s.State.Result = projection.Recognize(executor, s.State.Context, graph, s.Constants.Characters, s.State.Ct);
                        return;
                    }
                    executor.Execute(graph, s.State.Context, s.State.Ct, operation.Trace);
                    var probabilities = executor.Output(graph);
                    operation.Trace?.Probabilities(probabilities);
                    var decoded = CtcDecoder.Decode(probabilities, 40, s.Constants.Characters, s.State.Ct, operation.Checkpoint);
                    operation.Checkpoint?.Visit(OcrRecCheckpoint.BeforePublish);
                    s.State.Ct.ThrowIfCancellationRequested();
                    s.State.Result = decoded;
                }, new ConstantState(constants, state));
            }, new RunState(this, context, cancellationToken, ref result));
            cancellationToken.ThrowIfCancellationRequested();
            return InferenceStep<OcrRecResult>.Complete(result ?? throw new InvalidOperationException("Recognition produced no result."));
        }
        private PpOcrV4ImageSnapshot Input => input;
        private IOcrRecTrace? Trace => trace;
        private IOcrRecCheckpoint? Checkpoint => checkpoint;
        private int WorkspaceBytes => workspaceBytes;
        public override void Dispose() => input.Release();
    }

    internal readonly ref struct ConstantState(FixedGraphConstants constants, RunState state)
    { internal readonly FixedGraphConstants Constants = constants; internal readonly RunState State = state; }
    internal ref struct RunState(Operation operation, InferenceContext context, CancellationToken ct, ref OcrRecResult? result)
    {
        internal Operation Operation = operation;
        internal InferenceContext Context = context;
        internal CancellationToken Ct = ct;
        internal ref OcrRecResult? Result = ref result;
    }
}
