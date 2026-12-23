namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public sealed class YoloSession : IDisposable
{
    private readonly YoloModel _model;
    private readonly IYoloInferenceSession _inference;
    private readonly YoloPreprocessor _preprocessor;
    private readonly YoloPostProcessor _postprocessor;
    private readonly string[] _names;
    private readonly int[] _outputShape;
    private int _state;

    internal YoloSession(YoloModel model, IYoloInferenceSession inference,
        int[] outputShape, string[] names,
        IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint)
    {
        _model = model;
        _inference = inference;
        _outputShape = outputShape;
        _names = names;
        _preprocessor = new(preprocessCheckpoint);
        _postprocessor = new(postprocessCheckpoint);
    }

    public YoloBox[] Detect(in YoloImage image, YoloOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        Enter();
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            options ??= new YoloOptions();
            options.Validate();
            YoloLetterbox letterbox = _preprocessor.Prepare(
                in image, 640, _inference.Input.Span, cancellationToken);
            return Infer(in letterbox, options, cancellationToken);
        }
        finally
        {
            Volatile.Write(ref _state, 0);
        }
    }

    /// <summary>Detect from a normalized RGB [1,3,640,640] tensor with centered
    /// letterboxing. Use the original dimensions for mapping detections back.</summary>
    public YoloBox[] DetectNchw(ReadOnlySpan<float> input, int sourceWidth, int sourceHeight,
        YoloOptions? options = null, CancellationToken cancellationToken = default)
    {
        Enter();
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            options ??= new YoloOptions();
            options.Validate();
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceWidth);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceHeight);
            if (input.Length != 3 * 640 * 640)
                throw new ArgumentException("Expected a 640x640 RGB tensor.", nameof(input));
            var letterbox = YoloPreprocessor.GetLetterbox(sourceWidth, sourceHeight, 640,
                out _, out _);
            input.CopyTo(_inference.Input.Span);
            return Infer(in letterbox, options, cancellationToken);
        }
        finally
        {
            Volatile.Write(ref _state, 0);
        }
    }

    private void Enter()
    {
        int state = Interlocked.CompareExchange(ref _state, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0)
            throw new InvalidOperationException("YOLO session is busy.");
    }

    private YoloBox[] Infer(in YoloLetterbox letterbox, YoloOptions options,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _inference.Run(cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        YoloBox[] boxes = _postprocessor.Process(
            _inference.Output.Span, _outputShape, _names, options, cancellationToken);
        for (int index = 0; index < boxes.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            boxes[index] = _preprocessor.Restore(boxes[index], in letterbox);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return boxes;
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
