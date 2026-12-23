using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Image;

if (args.Length >= 1 && args[0] == "--vision")
    return VisionBenchmark.Run(args[1..]);

if (args.Length == 4 && args[0] == "--scaled-jpeg")
    return ScaledJpegBenchmark.Run(args[1], args[2], args[3]);

if (args.Length == 3 && args[0] == "--scaled-fixtures")
    return ScaledJpegFixtures.Run(args[1], args[2]);

if (args.Length == 3 && args[0] == "--verify-turbo")
    return TurboJpegVerification.Run(args[1], args[2]);

if (args.Length > 0 && args[0] == "--dataset")
    return DatasetBenchmark.Run(args[1..]);

if (args.Length < 2 || args.Length > 5 || args[0] == "--help")
{
    Console.Error.WriteLine("Usage: Maomi.LLM.Image.Benchmarks <image-directory> <json-output> [iterations=20] [warmup=3] [--include-end-to-end]");
    return args.Length == 1 && args[0] == "--help" ? 0 : 2;
}

string inputDirectory = Path.GetFullPath(args[0]);
string outputPath = Path.GetFullPath(args[1]);
int iterations = args.Length >= 3 ? int.Parse(args[2]) : 20;
int warmup = args.Length >= 4 ? int.Parse(args[3]) : 3;
bool includeEndToEnd = args.Length == 5 && args[4] == "--include-end-to-end";
ArgumentOutOfRangeException.ThrowIfLessThan(iterations, 1);
ArgumentOutOfRangeException.ThrowIfNegative(warmup);
if (args.Length == 5 && !includeEndToEnd)
    throw new ArgumentException("The final argument must be --include-end-to-end.");

string[] paths = Directory.EnumerateFiles(inputDirectory)
    .Where(path => path.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
        path.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
        path.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase))
    .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
    .ToArray();
if (paths.Length == 0)
    throw new DirectoryNotFoundException($"No PNG or JPEG files found in {inputDirectory}.");

ImagePixelFormat[] targets = Enum.GetValues<ImagePixelFormat>();
var results = new List<ImageResultReport>(paths.Length);
for (int pathIndex = 0; pathIndex < paths.Length; pathIndex++)
{
    string path = paths[pathIndex];
    string name = Path.GetFileName(path);
    byte[] encoded = File.ReadAllBytes(path);
    ImageBuffer reference = Decode(encoded);
    if (reference.Pixels.Length != reference.Width * reference.Height * 4)
        throw new InvalidDataException($"Decoded RGBA payload disagrees for {name}.");

    ImageView source = reference.View;
    var conversions = new List<ConversionReport>(targets.Length);
    foreach (ImagePixelFormat target in targets)
    {
        int length = ImageConverter.PackedByteCount(reference.Width, reference.Height, target);
        byte[] output = new byte[length];
        ImageConverter.Convert(in source, output, output.Length / reference.Height,
            target, default, default);
        Verify(reference.Pixels.Span, output, reference.Width * reference.Height, target);

        Action runConversion = RunConversion;
        for (int index = 0; index < warmup; index++) runConversion();
        long[] ticks = new long[iterations];
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        Measure(ticks, runConversion);
        long bytesAllocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
        Performance performance = PerformanceReport(ticks, (long)reference.Width * reference.Height * 4,
            bytesAllocated / iterations);
        conversions.Add(new(target.ToString(), output.Length, Convert.ToHexStringLower(SHA256.HashData(output)),
            performance));
        continue;

        void RunConversion()
        {
            ImageView view = reference.View;
            ImageConverter.Convert(in view, output, output.Length / reference.Height,
                target, default, default);
        }
    }

    Performance decode;
    {
        Action runDecode = () => _ = Decode(encoded);
        for (int index = 0; index < warmup; index++) runDecode();
        long[] ticks = new long[iterations];
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        Measure(ticks, runDecode);
        decode = PerformanceReport(ticks, encoded.Length,
            (GC.GetAllocatedBytesForCurrentThread() - allocated) / iterations);
    }

    Performance? endToEnd = null;
    ModelInputReport? modelInput = null;
    if (includeEndToEnd)
    {
        byte[] output = new byte[reference.Width * reference.Height * 3];
        void RunEndToEnd()
        {
            ImageBuffer decoded = Decode(encoded);
            ImageView decodedView = decoded.View;
            ImageConverter.Convert(in decodedView, output, decoded.Width * 3,
                ImagePixelFormat.Rgb24, default, default);
        }
        Action runEndToEnd = RunEndToEnd;
        for (int index = 0; index < warmup; index++) runEndToEnd();
        long[] ticks = new long[iterations];
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        Measure(ticks, runEndToEnd);
        endToEnd = PerformanceReport(ticks, reference.Width * reference.Height * 4L,
            (GC.GetAllocatedBytesForCurrentThread() - allocated) / iterations);
        modelInput = BenchmarkModelInput(encoded, output, warmup, iterations);
    }

    string encodedHash = Convert.ToHexStringLower(SHA256.HashData(encoded));
    string decodedHash = Convert.ToHexStringLower(SHA256.HashData(reference.Pixels.Span));
    AlphaStatistics alpha = AnalyzeAlpha(reference.Pixels.Span);
    results.Add(new(name, encodedHash, encoded.Length, reference.Width, reference.Height,
        decodedHash, alpha, decode, conversions, endToEnd, modelInput));
    Console.WriteLine($"[{pathIndex + 1}/{paths.Length}] {name}: {reference.Width}x{reference.Height}, " +
        $"decode p50 {decode.P50Ms:F3} ms, RGBA->BGR24 p50 " +
        $"{conversions.Single(item => item.Format == "Bgr24").Performance.P50Ms:F3} ms");
}

Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
var report = new BenchmarkReport(DateTimeOffset.UtcNow, Environment.OSVersion.ToString(),
    RuntimeInformation.OSArchitecture.ToString(), Environment.Version.ToString(), Avx2.IsSupported,
    Avx512F.IsSupported, Avx512Vbmi.IsSupported,
    Stopwatch.IsHighResolution, iterations, warmup,
    "OpenCV samples/data plus PngSuite fixtures mirrored by gagern/pngjs2",
    results);
File.WriteAllText(outputPath, JsonSerializer.Serialize(report,
    BenchmarkReportJsonContext.Default.BenchmarkReport));
Console.WriteLine($"Wrote {outputPath}");
return 0;

static ImageBuffer Decode(byte[] encoded) =>
    SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgba32);

static ModelInputReport BenchmarkModelInput(byte[] encoded, byte[] expectedRgb, int warmup, int iterations)
{
    const int size = 640;
    byte[] resized = new byte[size * size * 3];
    float[] tensor = new float[resized.Length];
    ImageBuffer rgb = SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24);
    if (!rgb.Pixels.Span.SequenceEqual(expectedRgb))
        throw new InvalidDataException("RGB24 decode differs from RGBA32 followed by conversion.");

    void Letterbox(ImageBuffer image)
    {
        ImageView view = image.View;
        ImageProcessor.Letterbox(in view, resized, size * 3, size, size, 114);
    }

    void ToTensor()
    {
        var view = new ImageView(resized, size, size, size * 3, ImagePixelFormat.Rgb24);
        ImageTensorConverter.ToNchw(in view, tensor);
    }

    Performance Time(Action action, int inputBytes)
    {
        for (int i = 0; i < warmup; i++) action();
        long[] ticks = new long[iterations];
        long before = GC.GetAllocatedBytesForCurrentThread();
        Measure(ticks, action);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        return PerformanceReport(ticks, inputBytes, allocated / iterations);
    }

    Performance decode = Time(() => _ = SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24), encoded.Length);
    Performance letterbox = Time(() => Letterbox(rgb), rgb.Pixels.Length);
    Performance nchw = Time(ToTensor, resized.Length);
    Performance pipeline = Time(() =>
    {
        Letterbox(SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24));
        ToTensor();
    }, encoded.Length);
    return new(size, decode, letterbox, nchw, pipeline,
        Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(tensor.AsSpan()))));
}

static void Measure(long[] ticks, Action action)
{
    for (int index = 0; index < ticks.Length; index++)
    {
        long start = Stopwatch.GetTimestamp();
        action();
        ticks[index] = Stopwatch.GetTimestamp() - start;
    }
}

static Performance PerformanceReport(long[] ticks, long bytes, long allocatedBytes)
{
    Array.Sort(ticks);
    double toMs = 1000d / Stopwatch.Frequency;
    double p50 = ticks[(ticks.Length - 1) / 2] * toMs;
    double p95 = ticks[(int)((long)(ticks.Length - 1) * 95 / 100)] * toMs;
    double mean = ticks.Average() * toMs;
    double minimum = ticks[0] * toMs;
    double maximum = ticks[^1] * toMs;
    double throughput = bytes / (1024d * 1024d) / (mean / 1000d);
    return new(p50, p95, mean, minimum, maximum, throughput, allocatedBytes);
}

static void Verify(ReadOnlySpan<byte> rgba, ReadOnlySpan<byte> actual, int pixels,
    ImagePixelFormat format)
{
    int bytesPerPixel = format.BytesPerPixel();
    if (actual.Length != pixels * bytesPerPixel)
        throw new InvalidDataException($"Converted byte count mismatch for {format}.");
    Span<byte> expected = stackalloc byte[4];
    for (int pixel = 0; pixel < pixels; pixel++)
    {
        int source = pixel * 4;
        int destination = pixel * bytesPerPixel;
        byte red = rgba[source];
        byte green = rgba[source + 1];
        byte blue = rgba[source + 2];
        byte alpha = rgba[source + 3];
        bool hasAlpha = format is ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
            ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32;
        if (!hasAlpha)
        {
            red = (byte)((red * alpha + 127) / 255);
            green = (byte)((green * alpha + 127) / 255);
            blue = (byte)((blue * alpha + 127) / 255);
        }

        int expectedLength = WriteExpected(expected, format, red, green, blue, alpha);
        if (!actual.Slice(destination, expectedLength).SequenceEqual(expected[..expectedLength]))
            throw new InvalidDataException($"Pixel {pixel} differs after conversion to {format}.");
    }
}

static AlphaStatistics AnalyzeAlpha(ReadOnlySpan<byte> rgba)
{
    byte minimum = 255;
    byte maximum = 0;
    int transparent = 0;
    int translucent = 0;
    for (int index = 3; index < rgba.Length; index += 4)
    {
        byte alpha = rgba[index];
        minimum = Math.Min(minimum, alpha);
        maximum = Math.Max(maximum, alpha);
        if (alpha == 0) transparent++;
        else if (alpha < 255) translucent++;
    }
    return new(minimum, maximum, transparent, translucent);
}

static int WriteExpected(Span<byte> target, ImagePixelFormat format, byte red, byte green,
    byte blue, byte alpha) => format switch
{
    ImagePixelFormat.Gray8 => WriteOne(target,
        (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8)),
    ImagePixelFormat.Rgb24 => WriteThree(target, red, green, blue),
    ImagePixelFormat.Bgr24 => WriteThree(target, blue, green, red),
    ImagePixelFormat.Rgba32 => WriteFour(target, red, green, blue, alpha),
    ImagePixelFormat.Bgra32 => WriteFour(target, blue, green, red, alpha),
    ImagePixelFormat.Argb32 => WriteFour(target, alpha, red, green, blue),
    ImagePixelFormat.Abgr32 => WriteFour(target, alpha, blue, green, red),
    _ => throw new ArgumentOutOfRangeException(nameof(format)),
};

static int WriteOne(Span<byte> target, byte first)
{ target[0] = first; return 1; }

static int WriteThree(Span<byte> target, byte first, byte second, byte third)
{ target[0] = first; target[1] = second; target[2] = third; return 3; }

static int WriteFour(Span<byte> target, byte first, byte second, byte third, byte fourth)
{ target[0] = first; target[1] = second; target[2] = third; target[3] = fourth; return 4; }

internal sealed record BenchmarkReport(DateTimeOffset Timestamp, string OperatingSystem,
    string Architecture, string RuntimeVersion, bool Avx2Supported, bool Avx512FSupported,
    bool Avx512VbmiSupported, bool HighResolutionTimer, int Iterations,
    int Warmup, string Dataset, List<ImageResultReport> Images);

internal sealed record ImageResultReport(string Name, string EncodedSha256, int EncodedBytes,
    int Width, int Height, string DecodedRgbaSha256, AlphaStatistics Alpha, Performance Decode,
    List<ConversionReport> Conversions, Performance? DecodeAndRgb24, ModelInputReport? ModelInput);

internal sealed record ModelInputReport(int TargetSize, Performance DecodeRgb24,
    Performance Letterbox, Performance ToNchw, Performance EndToEnd, string TensorSha256);

internal sealed record AlphaStatistics(byte Minimum, byte Maximum, int TransparentPixels,
    int TranslucentPixels);

internal sealed record ConversionReport(string Format, int OutputBytes, string OutputSha256,
    Performance Performance);

internal sealed record Performance(double P50Ms, double P95Ms, double MeanMs, double MinMs,
    double MaxMs, double MegabytesPerSecond, long AllocatedBytesPerOperation);

[JsonSourceGenerationOptions(WriteIndented = true,
    PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(BenchmarkReport))]
internal sealed partial class BenchmarkReportJsonContext : JsonSerializerContext;
