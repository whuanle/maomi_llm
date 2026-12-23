using System.Buffers;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Image;

internal static class DatasetBenchmark
{
    internal static int Run(string[] args)
    {
        if (args.Length < 2 || args.Length > 6)
        {
            Console.Error.WriteLine("Usage: Maomi.LLM.Image.Benchmarks --dataset <image-directory> <json-output> [degrees=1,2,4,8,14] [file|buffered|both] [conversion|model-input|model-input-reuse|model-input-fused|decode-reuse] [skia|turbo]");
            return 2;
        }

        string inputDirectory = Path.GetFullPath(args[0]);
        string outputPath = Path.GetFullPath(args[1]);
        int[] degrees = args.Length >= 3
            ? args[2].Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray()
            : [1, 2, 4, 8, Environment.ProcessorCount];
        string inputMode = args.Length >= 4 ? args[3] : "both";
        bool[] bufferInputs = inputMode switch
        {
            "file" => [false],
            "buffered" => [true],
            "both" => [false, true],
            _ => throw new ArgumentException("The input mode must be file, buffered, or both.", nameof(args)),
        };
        string pipeline = args.Length >= 5 ? args[4] : "conversion";
        string decoder = args.Length == 6 ? args[5] : "skia";
        if (decoder is not ("skia" or "turbo") ||
            (decoder == "turbo" && pipeline is not ("model-input-fused" or "decode-reuse")))
            throw new ArgumentException("Turbo requires model-input-fused or decode-reuse.", nameof(args));
        if (pipeline is not ("conversion" or "model-input" or "model-input-reuse" or "model-input-fused" or "decode-reuse"))
            throw new ArgumentException("Unknown image pipeline.", nameof(args));
        ArgumentOutOfRangeException.ThrowIfLessThan(degrees.Length, 1);
        foreach (int degree in degrees)
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(degree);

        string[] paths = Directory.EnumerateFiles(inputDirectory, "*", SearchOption.AllDirectories)
            .Where(path => path.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                path.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) ||
                path.EndsWith(".png", StringComparison.OrdinalIgnoreCase))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (paths.Length == 0)
            throw new DirectoryNotFoundException($"No JPEG or PNG files found in {inputDirectory}.");

        string datasetName = Path.GetFileName(inputDirectory.TrimEnd(Path.DirectorySeparatorChar));
        long encodedBytes = paths.Sum(path => new FileInfo(path).Length);
        var results = new List<DatasetRunReport>(degrees.Length * bufferInputs.Length);
        foreach (bool bufferInput in bufferInputs)
        {
            foreach (int degree in degrees)
            {
                DatasetRunReport result = Benchmark(paths, degree, bufferInput, pipeline, decoder);
                results.Add(result);
                Console.WriteLine($"[{result.Pipeline,-11}, {result.InputMode,-8}, DOP {degree,2}] " +
                    $"{result.ImagesPerSecond,7:F1} images/s, {result.EncodedMegabytesPerSecond,7:F1} MiB/s, " +
                    $"{result.TotalMilliseconds / 1000,6:F1}s, peak {result.PeakWorkingSetBytes / 1024d / 1024d,6:F0} MiB");
            }
        }

        DatasetBenchmarkReport report = new(
            DateTimeOffset.UtcNow,
            Environment.OSVersion.ToString(),
            RuntimeInformation.OSArchitecture.ToString(),
            Environment.Version.ToString(),
            Environment.ProcessorCount,
            Ssse3.IsSupported,
            Avx2.IsSupported,
            Avx512F.IsSupported,
            Avx512Vbmi.IsSupported,
            datasetName,
            paths.Length,
            encodedBytes,
            results);
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
        File.WriteAllText(outputPath, JsonSerializer.Serialize(report,
            DatasetBenchmarkReportJsonContext.Default.DatasetBenchmarkReport));
        Console.WriteLine($"Wrote {outputPath}");
        return 0;
    }

    private static DatasetRunReport Benchmark(string[] paths, int degree, bool bufferInput,
        string pipeline, string decoder)
    {
        bool decodeOnly = pipeline == "decode-reuse";
        bool modelInput = !decodeOnly && pipeline != "conversion";
        bool turbo = decoder == "turbo";
        int turboImages = 0;
        bool fused = pipeline == "model-input-fused";
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        Process process = Process.GetCurrentProcess();
        long initialManagedBytes = GC.GetTotalMemory(true);
        long initialAllocatedBytes = GC.GetTotalAllocatedBytes(false);
        int[] initialCollections = Enumerable.Range(0, GC.MaxGeneration + 1)
            .Select(GC.CollectionCount).ToArray();
        long readTicks = 0;
        long decodeTicks = 0;
        long conversionTicks = 0;
        long letterboxTicks = 0;
        long tensorTicks = 0;
        long fusedTicks = 0;
        long pixelCount = 0;
        long decodedBytes = 0;
        long checksum = 0;
        long peakWorkingSet = process.WorkingSet64;
        long peakManaged = initialManagedBytes;
        using var monitorCancellation = new CancellationTokenSource();
        Task monitor = Task.Run(async () =>
        {
            while (!monitorCancellation.IsCancellationRequested)
            {
                process.Refresh();
                InterlockedMax(ref peakWorkingSet, process.WorkingSet64);
                InterlockedMax(ref peakManaged, GC.GetTotalMemory(false));
                await Task.Delay(20).ConfigureAwait(false);
            }
        });

        Stopwatch overall = Stopwatch.StartNew();
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = degree };
        if (pipeline == "model-input-reuse" || fused || decodeOnly)
        {
            // The largest RGBA32 image in flower_photos requires 884,000 bytes.
            Parallel.ForEach(paths, parallel, () => ArrayPool<byte>.Shared.Rent(1024 * 1024),
                (path, _, buffer) =>
                {
                    ProcessImage(path, buffer);
                    return buffer;
                }, buffer => ArrayPool<byte>.Shared.Return(buffer));
        }
        else
        {
            Parallel.ForEach(paths, parallel, path => ProcessImage(path, null));
        }
        overall.Stop();

        void ProcessImage(string path, byte[]? buffer)
        {
            ImageView source;
            bool usedTurbo = false;
            ImagePixelFormat decodedFormat = modelInput && !fused
                ? ImagePixelFormat.Rgb24
                : ImagePixelFormat.Rgba32;
            long start = Stopwatch.GetTimestamp();
            if (bufferInput)
            {
                byte[] encoded = File.ReadAllBytes(path);
                Interlocked.Add(ref readTicks, Stopwatch.GetTimestamp() - start);
                start = Stopwatch.GetTimestamp();
                source = turbo
                    ? TurboJpegImageDecoder.DecodeInto(encoded, buffer!, out usedTurbo, decodedFormat)
                    : buffer is null
                    ? SkiaImageDecoder.Decode(encoded, decodedFormat).View
                    : SkiaImageDecoder.DecodeInto(encoded, buffer, decodedFormat);
            }
            else
            {
                using FileStream stream = File.OpenRead(path);
                Interlocked.Add(ref readTicks, Stopwatch.GetTimestamp() - start);
                start = Stopwatch.GetTimestamp();
                source = turbo
                    ? TurboJpegImageDecoder.DecodeInto(stream, buffer!, out usedTurbo, decodedFormat)
                    : buffer is null
                    ? SkiaImageDecoder.Decode(stream, decodedFormat).View
                    : SkiaImageDecoder.DecodeInto(stream, buffer, decodedFormat);
            }
            Interlocked.Add(ref decodeTicks, Stopwatch.GetTimestamp() - start);
            if (usedTurbo)
                Interlocked.Increment(ref turboImages);

            if (decodeOnly)
            {
                var p = source.Pixels;
                Interlocked.Add(ref checksum, p[0] + p[p.Length / 2] + p[^1]);
            }
            else if (modelInput)
            {
                const int modelWidth = 640;
                const int modelHeight = 640;
                int pixelBytes = checked(modelWidth * modelHeight * 3);
                int tensorValues = checked(modelWidth * modelHeight * 3);
                byte[]? resized = fused ? null : ArrayPool<byte>.Shared.Rent(pixelBytes);
                float[] tensor = ArrayPool<float>.Shared.Rent(tensorValues);
                try
                {
                    start = Stopwatch.GetTimestamp();
                    if (resized is null)
                    {
                        ImageTensorConverter.LetterboxToNchw(in source, tensor.AsSpan(0, tensorValues),
                            modelWidth, modelHeight, 114);
                        Interlocked.Add(ref fusedTicks, Stopwatch.GetTimestamp() - start);
                    }
                    else
                    {
                        ImageProcessor.Letterbox(in source, resized.AsSpan(0, pixelBytes),
                            modelWidth * 3, modelWidth, modelHeight, 114);
                        Interlocked.Add(ref letterboxTicks, Stopwatch.GetTimestamp() - start);
                        var modelPixels = new ImageView(resized.AsSpan(0, pixelBytes), modelWidth,
                            modelHeight, modelWidth * 3, ImagePixelFormat.Rgb24);
                        start = Stopwatch.GetTimestamp();
                        ImageTensorConverter.ToNchw(in modelPixels,
                            tensor.AsSpan(0, tensorValues));
                        Interlocked.Add(ref tensorTicks, Stopwatch.GetTimestamp() - start);
                    }
                    Interlocked.Add(ref checksum, (long)(tensor[0] * 1000 +
                        tensor[modelWidth * modelHeight] * 1000 + tensor[tensorValues - 1] * 1000));
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(tensor);
                    if (resized is not null)
                        ArrayPool<byte>.Shared.Return(resized);
                }
            }
            else
            {
                int outputLength = checked(source.Width * source.Height * 3);
                byte[] output = ArrayPool<byte>.Shared.Rent(outputLength);
                try
                {
                    start = Stopwatch.GetTimestamp();
                    ImageConverter.Convert(in source, output.AsSpan(0, outputLength), source.Width * 3,
                        ImagePixelFormat.Rgb24, default, default);
                    Interlocked.Add(ref conversionTicks, Stopwatch.GetTimestamp() - start);
                    if (outputLength == 0)
                        throw new InvalidDataException($"Invalid conversion result for {path}.");
                    Interlocked.Add(ref checksum,
                        output[0] + output[outputLength / 2] + output[outputLength - 1]);
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(output);
                }
            }

            Interlocked.Add(ref pixelCount, (long)source.Width * source.Height);
            Interlocked.Add(ref decodedBytes, source.Pixels.Length);
        }
        monitorCancellation.Cancel();
        monitor.GetAwaiter().GetResult();
        process.Refresh();
        InterlockedMax(ref peakWorkingSet, process.WorkingSet64);

        long allocatedBytes = GC.GetTotalAllocatedBytes(false) - initialAllocatedBytes;
        long[] collections = Enumerable.Range(0, GC.MaxGeneration + 1)
            .Select(index => (long)(GC.CollectionCount(index) - initialCollections[index])).ToArray();
        double tickToMilliseconds = 1000d / Stopwatch.Frequency;
        double totalMilliseconds = overall.Elapsed.TotalMilliseconds;
        long finalManaged = GC.GetTotalMemory(false);
        return new DatasetRunReport(
            pipeline,
            decoder,
            turboImages,
            bufferInput ? "buffered" : "file",
            degree,
            paths.Length,
            pixelCount,
            decodedBytes,
            totalMilliseconds,
            readTicks * tickToMilliseconds,
            decodeTicks * tickToMilliseconds,
            conversionTicks * tickToMilliseconds,
            letterboxTicks * tickToMilliseconds,
            tensorTicks * tickToMilliseconds,
            fusedTicks * tickToMilliseconds,
            paths.Length / overall.Elapsed.TotalSeconds,
            paths.Sum(path => new FileInfo(path).Length) / (1024d * 1024d) / overall.Elapsed.TotalSeconds,
            pixelCount / 1000000d / overall.Elapsed.TotalSeconds,
            allocatedBytes,
            allocatedBytes / paths.Length,
            peakWorkingSet,
            peakManaged,
            finalManaged,
            collections,
            checksum);
    }

    private static void InterlockedMax(ref long location, long value)
    {
        long current = Volatile.Read(ref location);
        while (value > current)
        {
            long previous = Interlocked.CompareExchange(ref location, value, current);
            if (previous == current)
                return;
            current = previous;
        }
    }
}

internal sealed record DatasetBenchmarkReport(
    DateTimeOffset Timestamp,
    string OperatingSystem,
    string Architecture,
    string RuntimeVersion,
    int ProcessorCount,
    bool Ssse3Supported,
    bool Avx2Supported,
    bool Avx512FSupported,
    bool Avx512VbmiSupported,
    string Dataset,
    int ImageCount,
    long EncodedBytes,
    List<DatasetRunReport> Runs);

internal sealed record DatasetRunReport(
    string Pipeline,
    string Decoder,
    int TurboImages,
    string InputMode,
    int DegreeOfParallelism,
    int ImageCount,
    long Pixels,
    long DecodedBytes,
    double TotalMilliseconds,
    double ReadMillisecondsAggregate,
    double DecodeMillisecondsAggregate,
    double ConversionMillisecondsAggregate,
    double LetterboxMillisecondsAggregate,
    double TensorMillisecondsAggregate,
    double FusedMillisecondsAggregate,
    double ImagesPerSecond,
    double EncodedMegabytesPerSecond,
    double MegapixelsPerSecond,
    long AllocatedBytes,
    long AllocatedBytesPerImage,
    long PeakWorkingSetBytes,
    long PeakManagedBytes,
    long FinalManagedBytes,
    long[] GcCollections,
    long Checksum);

[JsonSourceGenerationOptions(WriteIndented = true,
    PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(DatasetBenchmarkReport))]
internal sealed partial class DatasetBenchmarkReportJsonContext : JsonSerializerContext;
