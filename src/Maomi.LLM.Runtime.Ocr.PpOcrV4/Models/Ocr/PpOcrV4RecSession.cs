using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

/// <summary>Compatibility API for exclusive synchronous recognition of a borrowed image.
/// For Core task identities, queue limits and deadlines use InferenceRuntime.CreatePpOcrV4RecSession.</summary>
public sealed class PpOcrV4RecSession : ModelSession, IOcrRecognitionSession
{
    private readonly LoadedModel _model;
    private readonly ModelLease<FixedGraphPlanProfile,FixedGraphConstants> _lease;
    private readonly WorkspaceArena _arena;
    private readonly int _graphBytes;
    private readonly IOcrRecTrace? _trace;
    private readonly IOcrRecCheckpoint? _checkpoint;
    private PpOcrV4RecSession(LoadedModel model, ModelLease<FixedGraphPlanProfile,FixedGraphConstants> lease, IOcrRecTrace? trace, IOcrRecCheckpoint? checkpoint, CancellationToken ct) : base(lease)
    {
        _model = model; _lease = lease; _trace = trace; _checkpoint = checkpoint;
        checkpoint?.Visit(OcrRecCheckpoint.Constructing); ct.ThrowIfCancellationRequested();
        _graphBytes = lease.Profile.WorkspaceCapacity;
        _arena = lease.CreateWorkspace(checked(_graphBytes + FixedGraphPlanProfile.RecognitionScratchBytes), 64, ct);
        ct.ThrowIfCancellationRequested();
    }
    internal static PpOcrV4RecSession Create(LoadedModel model, IOcrRecTrace? trace = null, IOcrRecCheckpoint? checkpoint = null, CancellationToken ct = default)
    {
        ModelLease<FixedGraphPlanProfile,FixedGraphConstants> lease = model.AcquireSessionLease(PpOcrV4Runtime.Instance);
        try { return new(model, lease, trace, checkpoint, ct); }
        catch { lease.Dispose(); throw; }
    }
    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        EnterOperation();
        try
        {
            cancellationToken.ThrowIfCancellationRequested(); _ = ImagePreprocessor.RecognitionWidth(in image);
            OcrRecResult? result = null;
            RunState state = new(this, image, cancellationToken, ref result);
            _model.CpuScheduler.Execute(state, static (s, _) => s.Session.Compute(s), cancellationToken);
            return result ?? throw new InvalidOperationException("Recognition produced no result.");
        }
        finally { ExitOperation(); }
    }
    private void Compute(RunState state)
    {
        _lease.WithConstants(static (constants,outer) => outer.Session.WithWorkspaceBytes(outer.Session._arena, 0, outer.Session._arena.CapacityBytes, static (bytes, s) =>
        {
            var session = s.State.Session;
            var run = s.State;
            var region = session._trace is null && session._checkpoint is null ? s.Constants.Region : null;
            var executor = new FixedGraphExecutor(s.Constants.Graph, session._model.Kernels, session._lease, region);
            var graph = bytes[..session._graphBytes];
            ImagePreprocessor.Recognition(in run.Image, bytes[session._graphBytes..], executor.Input(graph), run.Ct, session._checkpoint);
            // Input storage may be reused by later nodes: observe it before execution.
            session._trace?.Input(executor.Input(graph));
            session._checkpoint?.Visit(OcrRecCheckpoint.AfterPreprocess); run.Ct.ThrowIfCancellationRequested();
            if (session._trace is null && session._checkpoint is null && s.Constants.Projection is { } projection)
            {
                run.Result = projection.Recognize(executor, default, graph, s.Constants.Characters, run.Ct);
                return;
            }
            executor.Execute(graph, run.Ct, session._trace);
            var probabilities = executor.Output(graph); session._trace?.Probabilities(probabilities);
            var result = CtcDecoder.Decode(probabilities, 40, s.Constants.Characters, run.Ct, session._checkpoint);
            session._checkpoint?.Visit(OcrRecCheckpoint.BeforePublish); run.Ct.ThrowIfCancellationRequested();
            run.Result = result;
        },new ConstantState(constants,outer)),state);
    }
    internal readonly ref struct ConstantState(FixedGraphConstants constants,RunState state) { internal readonly FixedGraphConstants Constants=constants; internal readonly RunState State=state; }
    internal ref struct RunState
    {
        internal PpOcrV4RecSession Session; internal ImageView Image; internal CancellationToken Ct; internal ref OcrRecResult? Result;
        internal RunState(PpOcrV4RecSession session, ImageView image, CancellationToken ct, ref OcrRecResult? result) { Session = session; Image = image; Ct = ct; Result = ref result; }
    }
}
internal interface IOcrRecTrace : IFixedGraphTrace { void Input(ReadOnlySpan<float> values); void Probabilities(ReadOnlySpan<float> values); }
internal enum OcrRecCheckpoint { Constructing, AfterPreprocess, BeforePublish }
internal interface IOcrRecCheckpoint : IImagePreprocessCheckpoint, IOcrCtcCheckpoint { void Visit(OcrRecCheckpoint checkpoint); }

