using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal sealed class PaddleCtcProgram(PaddleCtcDefinition definition, int graphBytes, PaddleCtcObserver? observer)
    : InferenceProgram<PaddleCtcImageSnapshot, OcrRecResult>
{
    public override int WorkspaceBytes => checked(graphBytes + FixedGraphPlanProfile.RecognitionScratchBytes);
    public override long OperationStateBytes => 5120;
    public override long GetInputBytes(PaddleCtcImageSnapshot input)
    {
        ArgumentNullException.ThrowIfNull(input);
        var image = input.View; _ = ImagePreprocessor.RecognitionWidth(in image);
        return input.RetainedBytes;
    }
    public override InferenceOperation<OcrRecResult> CreateOperation(PaddleCtcImageSnapshot input)
    { ArgumentNullException.ThrowIfNull(input); return new Operation(input, definition, observer, WorkspaceBytes); }
    public override void ReleaseInput(PaddleCtcImageSnapshot input) => input.Release();

    internal sealed class Operation(PaddleCtcImageSnapshot input, PaddleCtcDefinition definition,
        PaddleCtcObserver? observer, int workspaceBytes) : InferenceOperation<OcrRecResult>
    {
        private PaddleCtcImageSnapshot Input => input;
        private PaddleCtcObserver? Observer => observer;
        private int WorkspaceBytes => workspaceBytes;
        public override InferenceStep<OcrRecResult> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (context.Profile is not FixedGraphPlanProfile profile || profile.Definition != definition)
                throw new EngineException(EngineError.UnsupportedProfile, "Task profile does not match the registered module.", "profile");
            if (context.HasCache) throw new ArgumentException("Paddle CTC recognition does not use KV cache.");
            OcrRecResult? result = null;
            context.WithConstants(static (FixedGraphConstants constants, RunState state) =>
            {
                state.Context.WithWorkspace(0, state.Operation.WorkspaceBytes, static (bytes, outer) =>
                {
                    var run = outer.State; var operation = run.Operation;
                    var executor = new FixedGraphExecutor(outer.Constants.Graph, run.Context.Kernels, region: outer.Constants.Region);
                    int graphBytes = operation.WorkspaceBytes - FixedGraphPlanProfile.RecognitionScratchBytes;
                    var graph = bytes[..graphBytes]; var image = operation.Input.View;
                    ImagePreprocessor.Recognition(in image, bytes[graphBytes..], executor.Input(graph), run.Ct, operation.Observer);
                    operation.Observer?.Input(executor.Input(graph));
                    operation.Observer?.AfterPreprocess(); run.Ct.ThrowIfCancellationRequested();
                    if (operation.Observer is null && outer.Constants.Projection is { } projection)
                    {
                        run.Result = projection.Recognize(executor, run.Context, graph, outer.Constants.Characters, run.Ct);
                        return;
                    }
                    executor.Execute(graph, run.Context, run.Ct, operation.Observer);
                    var probabilities = executor.Output(graph); operation.Observer?.Probabilities(probabilities);
                    var decoded = CtcDecoder.Decode(probabilities, 40, outer.Constants.Characters, run.Ct, operation.Observer);
                    operation.Observer?.BeforePublish(); run.Ct.ThrowIfCancellationRequested();
                    run.Result = decoded;
                }, new ConstantState(constants, state));
            }, new RunState(this, context, cancellationToken, ref result));
            cancellationToken.ThrowIfCancellationRequested();
            return InferenceStep<OcrRecResult>.Complete(result ?? throw new InvalidOperationException("Recognition produced no result."));
        }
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
