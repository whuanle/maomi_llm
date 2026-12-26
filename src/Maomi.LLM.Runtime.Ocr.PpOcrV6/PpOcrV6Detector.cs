using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

/// <summary>Horizontal text bounds in original image pixels. Score is the mean foreground probability.</summary>
public readonly record struct PpOcrV6Box(int X, int Y, int Width, int Height, float Score);

/// <summary>Reusable CPU text detector for upright pages. Boxes are ordered by row, then by column.</summary>
public sealed class PpOcrV6Detector : IDisposable
{
    private readonly ModelLoader _loader;
    private readonly OnnxModel _model;
    private readonly OnnxSession _session;
    private readonly int _side;
    private readonly float _threshold;
    private readonly float[] _input, _map;
    private readonly byte[] _pixels;
    private readonly int[] _queue;
    private readonly object _gate = new();
    private bool _disposed;
    private readonly Memory.MemoryReservation? _sharedBuffers;

    // The owner closes the ONNX model after creating all sessions. Each
    // session retains one lease, and the caller owns the shared CPU scheduler.
    internal PpOcrV6Detector(ModelLoader loader, OnnxModel model)
    {
        _loader = loader;
        _model = model;
        _side = 640;
        _threshold = .4f;
        int area = _side * _side;
        _sharedBuffers = loader.Budget.Reserve(23L * area + 512);
        try
        {
            _input = new float[3 * area];
            _map = new float[area];
            _pixels = new byte[3 * area];
            _queue = new int[area];
            _session = model.CreateSession();
        }
        catch
        {
            _sharedBuffers.Dispose();
            throw;
        }
    }

    internal PpOcrV6Detector(string path, V6Profile profile, int side, CancellationToken ct)
    {
        _side = side;
        _threshold = profile.Size == "tiny" ? .4f : .45f;
        _input = new float[3 * side * side];
        _map = new float[side * side];
        _pixels = new byte[_input.Length];
        _queue = new int[_map.Length];
        _loader = profile.CreateLoader();
        try
        {
            _model = profile.Size == "tiny" && side == 640
                ? Tiny.Det.Fp32.TinyDetectorFp32.Load(_loader, path, ct)
                : _loader.LoadOnnx(path, [1, 3, side, side], ct);
            if (_model.Output.Elements != _map.Length) throw new InvalidDataException("Unexpected text score map.");
            if (profile.Size == "small" && side == 640 && _loader.Kernels.UsesFp32Fma &&
                System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported &&
                _model.Graph.Steps.Count == 242)
            {
                // The loader has verified the exact Small image digest. Other profiles retain the generic graph.
                _model.Specialize(4 << 20, BindSmall);
                ct.ThrowIfCancellationRequested();
            }
            _session = _model.CreateSession();
        }
        catch
        {
            _model?.Dispose();
            _loader.CpuScheduler.Dispose();
            throw;
        }
    }

    private static void BindSmall(CompiledGraph plan)
    {
        ReadOnlySpan<float> Weight(int index, int arg = 1) => plan.Constant(plan.At(index).Inputs[arg]);
        plan.BindRange(0, 1, 320, new Tiny.Det.Fp32.Spatial(3, Weight(0), Weight(0, 2)).Run);
        plan.BindRange(8, 9, 160, new Tiny.Det.Fp32.Spatial(48, Weight(8), Weight(8, 2)).Run);
        plan.BindRange(234, 235, 160, new Tiny.Det.Fp32.Sliding(Weight(234), Weight(234, 2)).Run);
        plan.BindRange(212, 212, 96, new SmallDepthwise(80, Weight(212), Weight(212, 2)).Run);
        plan.BindRange(221, 221, 96, new SmallDepthwise(160, Weight(221), Weight(221, 2)).Run);
        foreach (int i in new[] { 10, 172, 180, 213, 222 })
        {
            var n = plan.At(i);
            var kernel = new Tiny.Det.Fp32.Pointwise(n.Inputs[0].Shape[1], n.Shape[1], n.Shape[3],
                Weight(i), n.Inputs.Length == 3 ? Weight(i, 2) : default, i == 10);
            plan.BindRange(i, i == 10 ? 11 : i, n.Shape[2], kernel.Run);
        }
        // The last three pairs use 384 output channels and exceed the bounded tile workspace.
        foreach (int i in new[] { 19, 28, 37, 51, 60, 69, 83, 92, 107, 116 })
        {
            var n = plan.At(i);
            int plane = n.Shape[2] * n.Shape[3];
            var pair = new Tiny.Det.Fp32.GatedProjection(n.Inputs[0].Shape[1], n.Shape[1],
                plan.At(i + 6).Shape[1], plane, Weight(i), Weight(i, 2), Weight(i + 6), Weight(i + 6, 2),
                Weight(i + 1)[0], Weight(i + 3)[0], Weight(i + 5)[0]);
            int units = (plane + 23) / 24;
            if (i is not (37 or 69) && plan.BindRange(i, i + 7, units, pair.RunResidual)) continue;
            plan.BindRange(i, i + 6, units, pair.Run);
        }
    }

    private void RunMap(CancellationToken ct, bool allowWorkers)
    {
#if NET9_0_OR_GREATER
        if (_loader.Kernels.UsesFp32Fma && _model.Graph.Steps[^1].Operation == "Sigmoid")
        {
            _session.RunWithSigmoidConsumer(_input, _map, ForegroundSigmoid.Run, ct, allowWorkers);
            return;
        }
#endif
        if (allowWorkers) _session.Run(_input, _map, ct);
        else _session.RunSerial(_input, _map, ct);
    }

    /// <summary>Detect horizontal text regions without recognizing their contents.</summary>
    public IReadOnlyList<PpOcrV6Box> Detect(in ImageView page, CancellationToken cancellationToken = default)
        => DetectCore(page, cancellationToken, allowWorkers: true);

    /// <summary>Run detection on one CPU permit when the caller parallelizes across pages.</summary>
    public IReadOnlyList<PpOcrV6Box> DetectSingleThread(in ImageView page, CancellationToken cancellationToken = default)
        => DetectCore(page, cancellationToken, allowWorkers: false);

    private IReadOnlyList<PpOcrV6Box> DetectCore(in ImageView page, CancellationToken cancellationToken, bool allowWorkers)
    {
        lock (_gate)
        {
            if (_disposed) throw new EngineException(EngineError.Disposed, "Detection session closed.");
            cancellationToken.ThrowIfCancellationRequested();
            page.Validate();
            double scale = (double)_side / Math.Max(page.Width, page.Height);
            int width = Math.Max(1, (int)Math.Round(page.Width * scale));
            int height = Math.Max(1, (int)Math.Round(page.Height * scale));
            var bgr = _pixels.AsSpan(0, width * height * 3);
            ImagePreprocessor.ResizeBgr(page, width, height, bgr, cancellationToken);
            if (width != _side || height != _side) Array.Clear(_input);
            int plane = _map.Length;
            Span<float> blue = stackalloc float[256];
            Span<float> green = stackalloc float[256];
            Span<float> red = stackalloc float[256];
            for (int i = 0; i < 256; i++)
            {
                blue[i] = (i / 255f - .485f) / .229f;
                green[i] = (i / 255f - .456f) / .224f;
                red[i] = (i / 255f - .406f) / .225f;
            }
            for (int y = 0; y < height; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int src = y * width * 3;
                for (int x = 0; x < width; x++, src += 3)
                {
                    int dst = y * _side + x;
                    _input[dst] = blue[bgr[src]];
                    _input[dst + plane] = green[bgr[src + 1]];
                    _input[dst + 2 * plane] = red[bgr[src + 2]];
                }
            }
            RunMap(cancellationToken, allowWorkers);
            return Extract(width, height, page.Width, page.Height, cancellationToken);
        }
    }

    /// <summary>Detect and read each region using the supplied reusable line recognizer.</summary>
    public IReadOnlyList<(PpOcrV6Box Box, OcrRecResult Result)> Recognize(
        in ImageView page, IOcrRecognitionSession recognizer, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        var boxes = Detect(page, cancellationToken);
        var lines = new List<(PpOcrV6Box, OcrRecResult)>(boxes.Count);
        foreach (var box in boxes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int start = box.Y * page.StrideBytes + box.X * page.BytesPerPixel;
            var crop = new ImageView(page.Pixels[start..], box.Width, box.Height, page.StrideBytes, page.Format);
            lines.Add((box, recognizer.Run(crop, cancellationToken)));
        }
        return lines;
    }

    // Axis-aligned DB approximation for screenshots. Flood the score map in place;
    // marking on enqueue bounds the entire queue to one entry per pixel.
    private List<PpOcrV6Box> Extract(int w, int h, int originalWidth, int originalHeight, CancellationToken ct)
    {
        const float threshold = .2f;
        var boxes = new List<PpOcrV6Box>();
        for (int y = 0; y < h; y++)
        {
            ct.ThrowIfCancellationRequested();
            for (int x = 0; x < w; x++)
            {
                int index = y * _side + x;
                if (!(_map[index] > threshold)) continue;
                int left = x, right = x, top = y, bottom = y, count = 1;
                double sum = _map[index];
                _map[index] = 0;
                _queue[0] = index;
                for (int head = 0; head < count; head++)
                {
                    if ((head & 1023) == 0) ct.ThrowIfCancellationRequested();
                    int cy = Math.DivRem(_queue[head], _side, out int cx);
                    left = Math.Min(left, cx);
                    right = Math.Max(right, cx);
                    bottom = Math.Max(bottom, cy);
                    for (int row = Math.Max(0, cy - 1); row <= Math.Min(h - 1, cy + 1); row++)
                    for (int col = Math.Max(0, cx - 1); col <= Math.Min(w - 1, cx + 1); col++)
                    {
                        int next = row * _side + col;
                        if (!(_map[next] > threshold)) continue;
                        _queue[count++] = next;
                        sum += _map[next];
                        _map[next] = 0;
                    }
                }
                int bw = right + 1 - left, bh = bottom + 1 - top;
                if (bw < 3 || bh < 3 || sum / count < _threshold) continue;
                double border = 1.4 * bw * bh / (2 * (bw + bh));
                int x0 = Math.Max(0, (int)Math.Floor((left - border) * originalWidth / w));
                int y0 = Math.Max(0, (int)Math.Floor((top - border) * originalHeight / h));
                int x1 = Math.Min(originalWidth, (int)Math.Ceiling((right + 1 + border) * originalWidth / w));
                int y1 = Math.Min(originalHeight, (int)Math.Ceiling((bottom + 1 + border) * originalHeight / h));
                if (boxes.Count >= 3000) throw new EngineException(EngineError.InputLimitExceeded, "Too many text regions.");
                boxes.Add(new(x0, y0, x1 - x0, y1 - y0, (float)(sum / count)));
            }
        }

        boxes.Sort(static (a, b) => a.Y.CompareTo(b.Y));
        var byColumn = Comparer<PpOcrV6Box>.Create(static (a, b) => a.X.CompareTo(b.X));
        for (int i = 0; i < boxes.Count;)
        {
            int end = i + 1;
            int middle = boxes[i].Y + boxes[i].Height / 2;
            while (end < boxes.Count && boxes[end].Y <= middle) end++;
            boxes.Sort(i, end - i, byColumn);
            i = end;
        }
        return boxes;
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _session.Dispose();
            if (_sharedBuffers is not null)
            {
                _sharedBuffers.Dispose();
                return;
            }
            _model.Dispose();
            _loader.CpuScheduler.Dispose();
        }
    }
}
