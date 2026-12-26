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
            if (profile.Size is "small" or "medium" && _loader.Kernels.UsesFp32Fma)
            {
                int threshold = profile.Size == "small" ? 96 : 256;
                _model.Specialize(16 << 10, graph => BindProjections(graph, threshold));
            }
            _session = _model.CreateTop1Session(ct);
        }
        catch
        {
            _model?.Dispose();
            _loader.CpuScheduler.Dispose();
            throw;
        }
    }

    // All pinned Small and Medium graphs include MaxPool before AveragePool,
    // keeping the backbone in NCHW. The ranges borrow constants from the
    // compiled graph and leave the following bias Add at its original position.
    private static void BindProjections(CompiledGraph graph, int threshold)
    {
        for (int i = 0; i < graph.Graph.Steps.Count; i++)
        {
            var node = graph.At(i);
            if (node is not { Op: Op.Conv, Groups: 1, Kernel: [1, 1], Inputs.Length: 2,
                Strides: [1, 1], Pads: [0, 0, 0, 0], Shape: [1, _, 3 or 6 or 12, 80] } ||
                node.Shape[1] < threshold || node.Inputs[0].Shape[1] < threshold ||
                graph.Constant(node.Inputs[1]).IsEmpty) continue;
            graph.BindRange(i, i, 1, (x, y, _, _, token) =>
                WideProjection.Run(x, graph.Constant(node.Inputs[1]), y, node.Shape[2], token));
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
            // CTC removes class zero before reading the scores of retained characters.
            _session.Run(_input, _ids, _scores, cancellationToken, skipZeroClassScore: true);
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
