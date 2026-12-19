using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public sealed class YoloSession : IDisposable
{
    private readonly YoloModel _model;
    private readonly OnnxSession _onnx;
    private readonly MemoryReservation _buffers;
    private readonly YoloPreprocessor _preprocessor;
    private readonly YoloPostProcessor _postprocessor;
    private readonly string[] _names;
    private readonly int[] _outputShape;
    private float[] _input;
    private float[] _output;
    private int _state;

    internal YoloSession(YoloModel model, OnnxSession onnx, MemoryReservation buffers,
        float[] input, float[] output, int[] outputShape, string[] names,
        IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint)
    {
        _model = model;
        _onnx = onnx;
        _buffers = buffers;
        _input = input;
        _output = output;
        _outputShape = outputShape;
        _names = names;
        _preprocessor = new(preprocessCheckpoint);
        _postprocessor = new(postprocessCheckpoint);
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
            YoloLetterbox letterbox = _preprocessor.Prepare(in image, 640, _input, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            _onnx.Run(_input, _output, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            YoloBox[] boxes = _postprocessor.Process(
                _output, _outputShape, _names, options, cancellationToken);
            for (int index = 0; index < boxes.Length; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                boxes[index] = _preprocessor.Restore(boxes[index], in letterbox);
            }
            cancellationToken.ThrowIfCancellationRequested();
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
            _onnx.Dispose();
        }
        finally
        {
            try
            {
                _input.AsSpan().Clear();
                _output.AsSpan().Clear();
                _input = [];
                _output = [];
                _buffers.Dispose();
            }
            finally
            {
                _model.ReleaseSession();
            }
        }
    }
}
