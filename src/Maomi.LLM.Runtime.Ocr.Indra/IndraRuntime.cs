using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Ocr.Indra;

public static class IndraRuntime
{
    /// <summary>Load the five pinned files from a directory or its rec.onnx entry.</summary>
    public static IndraReader Load(string path, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Indra requires little-endian FP32.");
        string directory = Path.GetFullPath(path);
        if (!Directory.Exists(directory))
        {
            if (Path.GetFileName(directory) != "rec.onnx")
                throw new ArgumentException("Expected the Indra model directory or rec.onnx.", nameof(path));
            directory = Path.GetDirectoryName(directory)!;
        }
        return new IndraReader(directory, cancellationToken);
    }
}

public readonly record struct IndraBox(int X, int Y, int Width, int Height, float Score);
public sealed record IndraLine(IndraBox Box, OcrRecResult Result);

/// <summary>Managed CPU reader for single lines and upright pages. Each call owns its workspace.</summary>
public sealed class IndraReader : IOcrRecognitionSession
{
    private sealed record Models(Recognizer Base, Recognizer Cjk, Weights Script, Detector Detector);
    private Models? _models;

    internal IndraReader(string directory, CancellationToken ct)
    {
        using var meta = JsonDocument.Parse(Weights.Read(directory, "meta.json", ct));
        _models = new(new Recognizer(directory, meta.RootElement, false, ct),
            new Recognizer(directory, meta.RootElement, true, ct), new Weights(directory, "script.onnx", ct),
            new Detector(new Weights(directory, "det.onnx", ct)));
    }

    private Models Current => Volatile.Read(ref _models) ?? throw new ObjectDisposedException(nameof(IndraReader));

    public void Dispose() => Interlocked.Exchange(ref _models, null);

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        var models = Current;
        var gray = new GrayImage(image, cancellationToken);
        return gray.FindInk(cancellationToken) is { } box
            ? ReadLine(models, gray, box, cancellationToken) : OcrRecResult.Create("", 0, [], []);
    }

    public IReadOnlyList<IndraBox> Detect(in ImageView image, CancellationToken cancellationToken = default)
        => Current.Detector.Detect(new GrayImage(image, cancellationToken), cancellationToken).ConvertAll(Bounds);

    public IReadOnlyList<IndraLine> RecognizePage(in ImageView image, CancellationToken cancellationToken = default)
    {
        var models = Current;
        var gray = new GrayImage(image, cancellationToken);
        var boxes = models.Detector.Detect(gray, cancellationToken);
        var lines = new List<IndraLine>(boxes.Count);
        foreach (var box in boxes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var line = ReadLine(models, gray, box, cancellationToken);
            if (line.Text.Length != 0) lines.Add(new(Bounds(box), line));
        }
        return lines;
    }

    private static IndraBox Bounds(Region box)
        => new((int)box.Left, (int)box.Top, (int)Math.Ceiling(box.Right) - (int)box.Left,
            (int)Math.Ceiling(box.Bottom) - (int)box.Top, box.Score);

    private static OcrRecResult ReadLine(Models models, GrayImage image, Region box, CancellationToken ct)
    {
        using var work = new Workspace(ct);
        bool dark = image.IsDark(box);
        var band = image.Crop(work, box, dark, 1, out int width);
        float cjk = Classify(models.Script, band, width, work);
        OcrRecResult? candidate = null;
        if (cjk > 0)
        {
            candidate = models.Cjk.Run(work, band, width);
            if (cjk > .95f) return candidate;
        }
        var tall = image.Crop(work, box, dark, 3, out int tallWidth);
        var result = models.Base.Run(work, tall, tallWidth);
        return candidate?.MeanConfidence > result.MeanConfidence ? candidate : result;
    }

    // Only CJK has a separate recognizer in this bundle. Other script groups fall back to base.
    private static float Classify(Weights script, Map band, int width, Workspace work)
    {
        var x = Pool(work, band, average: true);
        for (int i = 0; i < 4; i++)
        {
            var conv = script.Conv(work, x, 78 + i * 3, activate: false);
            work.Release(x);
            x = Pool(work, conv, average: false);
            work.Release(conv);
        }
        Span<float> means = stackalloc float[64];
        int n = Math.Max(1, width / 32);
        for (int c = 0; c < 64; c++)
        {
            float sum = 0;
            foreach (float v in x.Plane(c)[..n]) sum += v;
            means[c] = sum / n;
        }
        Span<float> logits = stackalloc float[4];
        for (int i = 0; i < 4; i++)
            logits[i] = script["m.head.bias"][i] + Weights.Cpu.Dot(means, script["m.head.weight"].AsSpan(i * 64, 64));
        if (logits[1] <= logits[0] || logits[1] < logits[2] || logits[1] < logits[3]) return 0;
        float total = 0;
        foreach (float v in logits) total += MathF.Exp(v - logits[1]);
        return 1 / total;
    }

    private static Map Pool(Workspace work, Map x, bool average)
    {
        var output = work.Map(x.Channels, x.Height / 2, x.Width / 2);
        for (int c = 0; c < x.Channels; c++)
        {
            var src = x.Plane(c);
            var dst = output.Plane(c);
            for (int y = 0; y < output.Height; y++)
            for (int col = 0; col < output.Width; col++)
            {
                int i = 2 * (y * x.Width + col), j = i + x.Width;
                dst[y * output.Width + col] = average
                    ? (src[i] + src[i+1] + src[j] + src[j+1]) * .25f
                    : Math.Max(0, Math.Max(Math.Max(src[i], src[i+1]), Math.Max(src[j], src[j+1])));
            }
        }
        return output;
    }
}
