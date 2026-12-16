using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal sealed class SvtrRecognitionSession : IOcrRecognitionSession
{
    private readonly ModelLoader _loader;
    private readonly OnnxModel _model;
    private readonly OnnxTop1Session _session;
    private readonly byte[] _scratch = new byte[3 * 48 * 320];
    private readonly float[] _input = new float[3 * 48 * 320];
    private readonly int[] _ids = new int[40];
    private readonly float[] _scores = new float[40];
    private readonly string[] _labels;
    private readonly object _gate = new();
    private bool _disposed;

    internal SvtrRecognitionSession(string path, V6Profile profile, CancellationToken ct)
    {
        using var stream = V6Profile.Resource("svtr-characters.json");
        using var json = JsonDocument.Parse(stream);
        _labels = json.RootElement.EnumerateArray().Select(v => v.GetString()!).ToArray();
        _loader = profile.CreateLoader();
        try
        {
            _model = SvtrWeights.Load(_loader, path, profile, ct);
            if (_model.Output.Shape is not [1, 40, 18710] || _labels.Length != 18710)
                throw new InvalidDataException("Unexpected CTC output.");
            _session = _model.CreateTop1Session(ct);
        }
        catch
        {
            _model?.Dispose();
            _loader.CpuScheduler.Dispose();
            throw;
        }
    }

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        lock (_gate)
        {
            if (_disposed) throw new EngineException(EngineError.Disposed, "Recognition session closed.");
            image.Validate();
            if (image.Width * 48 <= image.Height * 320)
                PaddleCtcPreprocessor.Prepare48x320(image, _scratch, _input, cancellationToken);
            else
            {
                // Keep the complete detected line when it exceeds the fixed 320-pixel canvas.
                ImagePreprocessor.ResizeBgr(image, 320, 48, _scratch, cancellationToken);
                const int plane = 48 * 320;
                for (int i = 0; i < plane; i++)
                for (int c = 0; c < 3; c++)
                    _input[c * plane + i] = (_scratch[3 * i + c] / 255f - .5f) / .5f;
            }
            _session.Run(_input, _ids, _scores, cancellationToken);
            return CtcDecoder.DecodeTop1(_ids, _scores, _labels, cancellationToken);
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _session.Dispose();
            _model.Dispose();
            _loader.CpuScheduler.Dispose();
        }
    }
}
