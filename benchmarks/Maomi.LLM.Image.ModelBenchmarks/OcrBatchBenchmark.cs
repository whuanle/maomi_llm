using System.Diagnostics;
using System.Text.Json;
using TurboJpegImageDecoder = Maomi.LLM.Image.TurboJpegImageDecoder;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

internal static class OcrBatchBenchmark
{
    internal static void Run(string modelPath, string directory, string mode, string output, int repeats)
    {
        bool single = mode == "single";
        int workers = single ? 1 : int.Parse(mode);
        var files = Directory.GetFiles(directory, "*.jpg").Order(StringComparer.Ordinal).ToArray();
        if (files.Length == 0) throw new InvalidDataException("Missing JPEG lines.");
        var bytes = files.Select(File.ReadAllBytes).ToArray();
        var loader = new ModelLoader(new() { MaxControlledBytes = 512L << 20, MaxCpuConcurrency = workers },
            adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));
        using var model = loader.Load(modelPath);
        using var sequential = single ? model.CreatePpOcrV4RecSession() : null;
        using var batch = single ? null : model.CreatePpOcrV4RecBatch(workers);
        var results = new OcrRecResult[files.Length];
        var started = new long[files.Length];
        var elapsed = new double[files.Length];

        ImageView Decode(int i, CancellationToken token)
        {
            started[i] = Stopwatch.GetTimestamp();
            var rgb = TurboJpegImageDecoder.DecodeForResize(bytes[i], 320, 48, out _, false);
            return new ImageView(rgb.Pixels.Span, rgb.Width, rgb.Height, rgb.StrideBytes, ImagePixelFormat.Rgb24);
        }
        void Store(int i, OcrRecResult result)
        {
            results[i] = result;
            elapsed[i] = Stopwatch.GetElapsedTime(started[i]).TotalMilliseconds;
        }
        void Recognize(int count)
        {
            if (batch != null) batch.ForEach(count, Decode, Store);
            else for (int i = 0; i < count; i++)
            {
                var line = Decode(i, default);
                Store(i, sequential!.Run(in line));
            }
        }

        int warmup = Math.Min(bytes.Length, Math.Max(4, 2 * workers));
        long coldStart = Stopwatch.GetTimestamp();
        Recognize(warmup);
        double coldMs = Stopwatch.GetElapsedTime(coldStart).TotalMilliseconds;
        var firstResults = repeats > 0 ? results[..warmup] : null;
        long allocated = GC.GetTotalAllocatedBytes(true);
        long start = Stopwatch.GetTimestamp();
        Recognize(bytes.Length);
        double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
        allocated = GC.GetTotalAllocatedBytes(true) - allocated;
        double[]? repeatedMs = null;
        double? repeatedSeconds = null;
        if (repeats > 0)
        {
            var previous = results;
            results = new OcrRecResult[files.Length];
            var initialMs = elapsed;
            elapsed = new double[files.Length];
            repeatedMs = new double[files.Length * repeats];
            repeatedSeconds = 0;
            for (int pass = 0; pass < repeats; pass++)
            {
                start = Stopwatch.GetTimestamp();
                Recognize(bytes.Length);
                repeatedSeconds += Stopwatch.GetElapsedTime(start).TotalSeconds;
                elapsed.CopyTo(repeatedMs, pass * files.Length);
                for (int i = 0; i < files.Length; i++)
                    Verify(previous[i], results[i]);
            }
            for (int i = 0; i < warmup; i++)
                Verify(previous[i], firstResults![i]);
            results = previous;
            elapsed = initialMs;
        }
        using var process = Process.GetCurrentProcess();
        var report = new
        {
            Mode = mode, Runtime = Environment.Version.ToString(), CpuCount = Environment.ProcessorCount,
            Count = files.Length, Workers = workers, PeakWorkers = loader.CpuScheduler.HighWaterCompute,
            Seconds = seconds, LinesPerSecond = files.Length / seconds,
            Warmup = warmup, ColdMs = coldMs, RepeatedBatches = repeats, RepeatedSeconds = repeatedSeconds, RepeatedMs = repeatedMs,
            AllocatedBytesPerLine = allocated / (double)files.Length, PeakWorkingSet = process.PeakWorkingSet64,
            ReservedBytes = loader.Budget.ReservedBytes, ModelBytes = model.ControlledBytes,
            Rows = results.Select((r, i) => new
            {
                Id = Path.GetFileNameWithoutExtension(files[i]), Ms = elapsed[i], r.Text, r.CharacterIds,
                Confidence = BitConverter.SingleToInt32Bits(r.MeanConfidence),
                Scores = r.Probabilities.Select(BitConverter.SingleToInt32Bits)
            })
        };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
        File.WriteAllText(output, JsonSerializer.Serialize(report));
        Console.WriteLine($"{mode} {files.Length} lines {report.LinesPerSecond:F2}/s peak workers {report.PeakWorkers}");
    }

    private static void Verify(OcrRecResult a, OcrRecResult b)
    {
        if (a.Text != b.Text || !a.CharacterIds.SequenceEqual(b.CharacterIds) ||
            BitConverter.SingleToInt32Bits(a.MeanConfidence) != BitConverter.SingleToInt32Bits(b.MeanConfidence) ||
            !a.Probabilities.Select(BitConverter.SingleToInt32Bits).SequenceEqual(b.Probabilities.Select(BitConverter.SingleToInt32Bits)))
            throw new InvalidDataException("OCR result changed between passes.");
    }
}
