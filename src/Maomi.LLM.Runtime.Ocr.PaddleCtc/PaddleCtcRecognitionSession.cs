using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// ImageView cannot escape the caller's synchronous CPU permit.
internal sealed class PaddleCtcRecognitionSession : ModelSession, IOcrRecognitionSession
{
    private readonly LoadedModel _model;
    private readonly ModelLease<FixedGraphPlanProfile, FixedGraphConstants> _lease;
    private readonly WorkspaceArena _arena;

    internal PaddleCtcRecognitionSession(LoadedModel model, ModelLease<FixedGraphPlanProfile, FixedGraphConstants> lease)
        : base(lease)
    {
        _model = model;
        _lease = lease;
        _arena = lease.CreateWorkspace(checked(lease.Profile.FastWorkspaceCapacity +
            FixedGraphPlanProfile.RecognitionScratchBytes), 64, default);
    }

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        EnterOperation();
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            _ = ImagePreprocessor.RecognitionWidth(in image);
            OcrRecResult? result = null;
            var state = new RunState(this, image, cancellationToken, ref result);
            _model.CpuScheduler.Execute(state, static (s, _) => s.Session.Compute(s), cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return result ?? throw new InvalidOperationException("Recognition produced no result.");
        }
        finally { ExitOperation(); }
    }

    private void Compute(RunState state)
    {
        _lease.WithConstants(static (constants, outer) =>
            outer.Session.WithWorkspaceBytes(outer.Session._arena, 0, outer.Session._arena.CapacityBytes, static (bytes, s) =>
            {
                var run = s.State;
                var session = run.Session;
                var executor = new FixedGraphExecutor(s.Constants.Graph, session._model.Kernels, session._lease, s.Constants.Region);
                int size = session._lease.Profile.FastWorkspaceCapacity;
                var graph = bytes[..size];
                ImagePreprocessor.Recognition(in run.Image, bytes[size..], executor.Input(graph), run.Token, null);
                if (s.Constants.Projection is { } projection)
                {
                    run.Result = projection.Recognize(executor, default, graph, s.Constants.Characters, run.Token);
                    return;
                }
                executor.Execute(graph, run.Token);
                run.Result = CtcDecoder.Decode(executor.Output(graph), 40, s.Constants.Characters, run.Token, null);
            }, new ConstantState(constants, outer)), state);
    }

    internal readonly ref struct ConstantState(FixedGraphConstants constants, RunState state)
    {
        internal readonly FixedGraphConstants Constants = constants;
        internal readonly RunState State = state;
    }

    internal ref struct RunState(PaddleCtcRecognitionSession session, ImageView image, CancellationToken token, ref OcrRecResult? result)
    {
        internal PaddleCtcRecognitionSession Session = session;
        internal ImageView Image = image;
        internal CancellationToken Token = token;
        internal ref OcrRecResult? Result = ref result;
    }
}
