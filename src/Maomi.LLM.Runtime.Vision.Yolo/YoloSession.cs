using System.Diagnostics;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal interface IYoloDetectionPhaseObserver
{
    void PreprocessCompleted(long elapsedTicks);

    void InferenceCompleted(long elapsedTicks);

    void PostprocessCompleted(long elapsedTicks);
}

public sealed class YoloSession : IDisposable
{
    private readonly YoloModel _model;
    private readonly IYoloInferenceSession _inference;
    private readonly YoloPreprocessor _preprocessor;
    private readonly YoloPostProcessor _postprocessor;
    private readonly IYoloDetectionPhaseObserver? _phaseObserver;
    private readonly string[] _names;
    private readonly int[] _outputShape;
    private int _state;

    internal YoloSession(YoloModel model, IYoloInferenceSession inference,
        int[] outputShape, string[] names,
        IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint,
        IYoloDetectionPhaseObserver? phaseObserver = null)
    {
        _model = model;
        _inference = inference;
        _outputShape = outputShape;
        _names = names;
        _preprocessor = new(preprocessCheckpoint);
        _postprocessor = new(postprocessCheckpoint);
        _phaseObserver = phaseObserver;
    }

    public YoloBox[] Detect(in YoloImage image, YoloOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        int state = Interlocked.CompareExchange(ref _state, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0)
            throw new InvalidOperationException("YOLO session is busy.");
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            options ??= new YoloOptions();
            options.Validate();
            long preprocessStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
            YoloLetterbox letterbox = _preprocessor.Prepare(
                in image, 640, _inference.Input.Span, cancellationToken);
            if (_phaseObserver is IYoloDetectionPhaseObserver preprocessObserver)
                preprocessObserver.PreprocessCompleted(
                    Stopwatch.GetElapsedTime(preprocessStarted, Stopwatch.GetTimestamp()).Ticks);
            cancellationToken.ThrowIfCancellationRequested();
            long inferenceStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
            _inference.Run(cancellationToken);
            if (_phaseObserver is IYoloDetectionPhaseObserver inferenceObserver)
                inferenceObserver.InferenceCompleted(
                    Stopwatch.GetElapsedTime(inferenceStarted, Stopwatch.GetTimestamp()).Ticks);
            cancellationToken.ThrowIfCancellationRequested();
            long postprocessStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
            YoloBox[] boxes = _postprocessor.Process(
                _inference.Output.Span, _outputShape, _names, options, cancellationToken);
            for (int index = 0; index < boxes.Length; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                boxes[index] = _preprocessor.Restore(boxes[index], in letterbox);
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (_phaseObserver is IYoloDetectionPhaseObserver postprocessObserver)
                postprocessObserver.PostprocessCompleted(
                    Stopwatch.GetElapsedTime(postprocessStarted, Stopwatch.GetTimestamp()).Ticks);
            return boxes;
        }
        finally
        {
            Volatile.Write(ref _state, 0);
        }
    }

    public void Dispose()
    {
        int state = Interlocked.CompareExchange(ref _state, 2, 0);
        if (state == 1)
            throw new InvalidOperationException("YOLO session is busy.");
        if (state == 2)
            return;
        try
        {
            _inference.Dispose();
        }
        finally
        {
            _model.ReleaseSession();
        }
    }
}
