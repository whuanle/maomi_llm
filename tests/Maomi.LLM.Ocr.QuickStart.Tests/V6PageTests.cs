using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

// Optional integration suite against a local ModelDownloader cache and the public OCR sample images.
internal static class V6PageTests
{
    internal static void Run(string root)
    {
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported)
        {
            CheckDepthwise(80);
            CheckDepthwise(160);
        }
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
            if (size == "tiny")
                CheckShared(path, page, lines.Select(x => x.Box).ToArray());
            else
            {
                Expect<OperationCanceledException>(() => detector.DetectSingleThread(page.AsView(), cancelled));
                if (!detector.DetectSingleThread(page.AsView()).SequenceEqual(lines.Select(x => x.Box)))
                    throw new InvalidDataException("Small detector mismatch after cancellation.");
                using var reduced = PpOcrV6Runtime.LoadDetector(path, 320);
                if (!reduced.Detect(page.AsView()).SequenceEqual(reduced.DetectSingleThread(page.AsView())))
                    throw new InvalidDataException("Small 320px fallback mismatch.");
            }
            var blank = new byte[128 * 96];
            if (detector.Detect(new ImageView(blank, 128, 96, 128, ImagePixelFormat.Gray8)).Count != 0)
                throw new InvalidDataException("Unexpected regions in a blank image.");
            detector.Dispose();
            Expect<EngineException>(() => detector.Detect(page.AsView()));
        }
        Console.WriteLine("PASS PP-OCRv6 Small / Medium recognition and Tiny / Small detection.");
    }

    private static void CheckDepthwise(int side)
    {
        var rng = new Random(43);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() - .5f).ToArray();
        int plane = side * side;
        var weights = Values(96 * 49);
        var bias = Values(96);
        var kernel = new SmallDepthwise(side, weights, bias);
        var x = new float[96 * plane];
        Values(2 * plane).CopyTo(x, 94 * plane);
        var y = new float[x.Length];
        Array.Fill(y, float.NaN);
        Expect<OperationCanceledException>(() => kernel.Run(x, y, 94, 96, new(true)));
        kernel.Run(x, y, 94, 96, default);
        if (!float.IsNaN(y[94 * plane - 1])) throw new InvalidDataException("Unexpected write before channel.");
        for (int c = 94; c < 96; c++)
        for (int row = 0; row < side; row++)
        for (int col = 0; col < side; col++)
        {
            float sum = bias[c];
            for (int k = 0; k < 49; k++)
            {
                int r = row + k / 7 - 3, t = col + k % 7 - 3;
                float pixel = (uint)r < side && (uint)t < side ? x[c * plane + r * side + t] : 0f;
                sum = MathF.FusedMultiplyAdd(pixel, weights[c * 49 + k], sum);
            }
            if (y[c * plane + row * side + col] != sum)
                throw new InvalidDataException($"Small depthwise mismatch at {side}/{c}/{row}/{col}.");
        }
    }

    private static void CheckShared(string path, OcrImage page, PpOcrV6Box[] expected)
    {
        var loader = new ModelLoader(new()
        {
            MaxSessions = 2, MaxCpuConcurrency = 2, MaxControlledBytes = 192L << 20,
            CpuKernels = new() { AllowFp32Accumulation = true }
        });
        using var scheduler = loader.CpuScheduler;
        Expect<ArgumentOutOfRangeException>(() => PpOcrV6Runtime.LoadTinyDetectorSessions(loader, path, 3));
        var sessions = PpOcrV6Runtime.LoadTinyDetectorSessions(loader, path, 2);
        long pairBytes = loader.Budget.ReservedBytes;
        try
        {
            if (loader.Budget.ActiveSessions != 2) throw new InvalidOperationException("Missing shared leases.");
            Expect<OperationCanceledException>(() => sessions[0].DetectSingleThread(page.AsView(), new(true)));
            var blank = new byte[128 * 96];
            Parallel.Invoke(
                () =>
                {
                    if (!sessions[0].DetectSingleThread(page.AsView()).SequenceEqual(expected))
                        throw new InvalidDataException("Single-worker detection mismatch.");
                },
                () =>
                {
                    if (sessions[1].DetectSingleThread(new ImageView(blank, 128, 96, 128, ImagePixelFormat.Gray8)).Count != 0)
                        throw new InvalidDataException("Cross-session detector contamination.");
                });
            sessions[0].Dispose();
            if (!sessions[1].Detect(page.AsView()).SequenceEqual(expected))
                throw new InvalidDataException("Shared detector failed after releasing another session.");
        }
        finally { foreach (var session in sessions) session.Dispose(); }
        if (loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != 0 || scheduler.HighWaterCompute > 2)
            throw new InvalidOperationException("Shared detector budget mismatch.");

        // Use the measured size on this CPU. A budget one byte below the
        // pair admits one detector and forces rollback on the second.
        var small = new ModelLoader(new()
        {
            MaxSessions = 2, MaxCpuConcurrency = 2, MaxControlledBytes = pairBytes - 1,
            CpuKernels = new() { AllowFp32Accumulation = true }
        });
        using var smallScheduler = small.CpuScheduler;
        Expect<EngineException>(() => PpOcrV6Runtime.LoadTinyDetectorSessions(small, path, 2));
        if (small.Budget.ActiveSessions != 0 || small.Budget.ReservedBytes != 0)
            throw new InvalidOperationException("A failed detector pool retained its first lease.");
    }

    private static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new Exception($"Expected {typeof(T).Name}.");
    }
}
