using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

// Optional integration suite against a local ModelDownloader cache and the public OCR sample images.
internal static class V6PageTests
{
    internal static void Run(string root)
    {
        var page = OcrImage.Load(Path.Combine(root, "images", "agenda.png"));
        var sample = OcrImage.Load(Path.Combine(root, "images", "line-0.png"));
        var cancelled = new CancellationToken(true);
        foreach (var size in new[] { "small", "medium" })
        foreach (var format in new[] { "onnx", "safetensors", "gguf-f16", "gguf-f32" })
        {
            string name = format switch
            {
                "onnx" => "inference.onnx",
                "safetensors" => "model.safetensors",
                _ => $"PP-OCRv6_{size}_rec-{format[5..]}.gguf"
            };
            string path = Path.Combine(root, $"pp-ocrv6-{size}-rec-{format}", name);
            using var session = PpOcrV6Runtime.Load(path);
            Expect<OperationCanceledException>(() => session.Run(sample.AsView(), cancelled));
            if (session.Run(sample.AsView()).Text != "猫咪智能助手") throw new InvalidDataException(path);
            Expect<EngineException>(() => PpOcrV6Runtime.LoadDetector(path).Dispose());
            session.Dispose();
            Expect<EngineException>(() => session.Run(sample.AsView()));
        }

        using var recognizer = PpOcrV6Runtime.Load(Path.Combine(root, "pp-ocrv6-small-rec-safetensors", "model.safetensors"));
        foreach (var size in new[] { "tiny", "small" })
        {
            string path = Path.Combine(root, $"pp-ocrv6-{size}-det-onnx", "inference.onnx");
            Expect<ArgumentOutOfRangeException>(() => PpOcrV6Runtime.LoadDetector(path, 641).Dispose());
            Expect<EngineException>(() => PpOcrV6Runtime.Load(path).Dispose());
            using var detector = PpOcrV6Runtime.LoadDetector(path);
            Expect<OperationCanceledException>(() => detector.Detect(page.AsView(), cancelled));
            var lines = detector.Recognize(page.AsView(), recognizer);
            string[] expected = ["09:30", "文档识别入门", "报告厅", "10:30", "智能检索实战",
                "会议室A", "14:00", "模型部署与优化", "会议室B"];
            if (!lines.Skip(5).Take(9).Select(line => line.Result.Text).SequenceEqual(expected))
                throw new InvalidDataException("Agenda row order or recognition mismatch.");
            foreach (var (box, _) in lines)
                _ = page.Crop(box.X, box.Y, box.Width, box.Height);
            var blank = new byte[128 * 96];
            if (detector.Detect(new ImageView(blank, 128, 96, 128, ImagePixelFormat.Gray8)).Count != 0)
                throw new InvalidDataException("Unexpected regions in a blank image.");
            detector.Dispose();
            Expect<EngineException>(() => detector.Detect(page.AsView()));
        }
        Console.WriteLine("PASS PP-OCRv6 Small / Medium recognition and Tiny / Small detection.");
    }

    private static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new Exception($"Expected {typeof(T).Name}.");
    }
}
