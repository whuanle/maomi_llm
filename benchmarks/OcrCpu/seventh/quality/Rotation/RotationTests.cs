using Maomi.LLM.Runtime.Models.Ocr;

internal static class RotationTests
{
    private sealed class Stub(params OcrRecResult[] responses) : IOcrRecognitionSession
    {
        public readonly List<(int Width, int Height, byte[] Pixels)> Seen = new();
        public CancellationTokenSource? Stop { get; init; }

        public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Seen.Add((image.Width, image.Height, image.CopyPackedPixels()));
            if (Seen.Count == 2) Stop?.Cancel();
            return responses[Seen.Count - 1];
        }

        public void Dispose() { }
    }

    private static OcrRecResult Result(string text, float probability) => OcrRecResult.Create(text, probability, [], []);
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void Pixels(Stub stub, int index, OcrImage source)
    {
        var expected = LineFit.Prepare(source);
        var (width, height, pixels) = stub.Seen[index];
        Check(width == expected.Width && height == expected.Height &&
              pixels.AsSpan().SequenceEqual(expected.CopyPackedPixels()), $"Wrong image #{index}");
    }

    public static void Run()
    {
        // 72x72 RGB test pattern. Channel c at (x,y) equals 14*((x+2*y+7*c)%17).
        var parent = OcrImage.Load(Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAEgAAABICAIAAADajyQQAAAA9UlEQVR4nO3X0bCGAAAF4UMQQQQRRBBBBBFE8BNEEEEEEUQQQSjX4TztnVmAndnXL9meYX/H3zcdmc9hucb1nrZn3t/l961HtnPYr/F3T8czn+9yfev9L5LA/+qE/lcngf/VSeB/dRL4X50E/lcngf/VSeB/dRL4X50E/lcngf/VSeB/dRL4X50E/lcngf/1Cf2vTQL/E5pCE/InNIUm5E9oCk3In9AUmpA/oSk0IX9CU2hC/oSm0IT8CU2hCfkTmkIT8ic0hSbkT2gKTcqf0BSajD+hKTQhf0JTaEL+hKbQhPwJTaEJ+ROaQhPyJzSFJuSvTv4AVCmTj3OVKtcAAAAASUVORK5CYII="));
        var line = parent.Crop(2, 3, 10, 12);
        var low = Result("ab", .4f);
        var left = Result("左转", .8f);
        var right = Result("右转", .8f);
        var tie = new Stub(low, left, right);
        Check(tie.RecognizeWithRotation48x320(line) == left, "Prefer counterclockwise for equal scores");
        Pixels(tie, 0, line);
        Pixels(tie, 1, line.Rotate(-90));
        Pixels(tie, 2, line.Rotate(90));
        var tall = parent.Crop(3, 2, 4, 66);
        var longer = Result("更长结果", .79f);
        var fitted = new Stub(Result("", 1f), left, longer);
        Check(fitted.RecognizeWithRotation48x320(tall) == longer, "Length reward");
        Pixels(fitted, 1, tall.Rotate(-90));
        Pixels(fitted, 2, tall.Rotate(90));
        var wide = parent.Crop(2, 5, 66, 4);
        var direct = new Stub(low);
        Check(direct.RecognizeWithRotation48x320(wide) == low, "Wide crop must run once");
        Pixels(direct, 0, wide);
        Check(new Stub(low).RecognizeWithRotation48x320(parent.Crop(2, 1, 3, 19)) == low, "Tiny crop");
        Check(new Stub(low).RecognizeWithRotation48x320(parent.Crop(2, 1, 10, 11)) == low, "Short crop");
        var high = Result("ok", .7f);
        Check(new Stub(high).RecognizeWithRotation48x320(line) == high, "High confidence");
        var filtered = new Stub(low, Result(" 🐈 ", .99f), Result("AB", .54f));
        Check(filtered.RecognizeWithRotation48x320(line) == low, "Unicode length and lower bound");
        var old = Result("test", .6f);
        Check(new Stub(old, left, Result("test", .61f)).RecognizeWithRotation48x320(line) == old,
              "Truncated and marginal improvements");
        using var cts = new CancellationTokenSource();
        var cancelled = new Stub(low, left, right) { Stop = cts };
        try
        {
            cancelled.RecognizeWithRotation48x320(line, cts.Token);
            throw new InvalidOperationException("Expected cancellation");
        }
        catch (OperationCanceledException) when (cancelled.Seen.Count == 2) { }
        Check(new Stub(low, left, right).RecognizeWithRotation48x320(line) == left, "Post-cancellation reuse");
        Console.WriteLine("Rotation checks passed");
    }
}
