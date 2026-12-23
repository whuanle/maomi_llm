using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static partial class VisionBenchmark
{
    // The uncompressed 5121 x 3073 BMP exceeds the normal 32 MiB encoded limit.
    private static readonly ImageDecodeOptions Limits = new() { MaximumEncodedBytes = 64 * 1024 * 1024 };

#if COMPARE_IMAGESHARP
    private static readonly SixLabors.ImageSharp.Formats.DecoderOptions SingleThread = new()
    {
        Configuration = DecodeConfiguration()
    };

    private static SixLabors.ImageSharp.Configuration DecodeConfiguration()
    {
        var options = SixLabors.ImageSharp.Configuration.Default.Clone();
        options.MaxDegreeOfParallelism = 1;
        return options;
    }
#endif
    private sealed record Sample(string Id, string Path, int Pixels, byte[] Encoded, ImageBuffer? Source);

    private sealed class Worker(int size, int maxPixels)
    {
        internal readonly byte[] Pixels = GC.AllocateUninitializedArray<byte>(maxPixels * 4);
        internal readonly byte[] Resized = GC.AllocateUninitializedArray<byte>(size * size * 3);
        internal readonly float[] Tensor = GC.AllocateUninitializedArray<float>(size * size * 3);
        internal readonly YoloPreprocessor Yolo = new();
        internal TurboReference? Reference;
    }

    private readonly record struct Measurement(long Start, long Finish, int Worker, int Checksum);

    public static int Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("Expected --vision <list.tsv> <stage> <workers> <size> <output.csv>");
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        string stage = args[1];
        bool pinWorkers = stage.StartsWith("pin-", StringComparison.Ordinal);
        if (pinWorkers)
            stage = stage["pin-".Length..];
        int workers = int.Parse(args[2]);
        int size = int.Parse(args[3]);
        string output = args[4];
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size);
        bool preload = stage is "rgba" or "rgb" or "bgra" or "bgr" or "yolo" or "split" or
            "nearest" or "bilinear" or "letterbox" or "crop" or "convert" or "gray" or "to-nchw";
        var format = stage switch
        {
            "rgba" or "convert" => ImagePixelFormat.Rgba32,
            "bgra" => ImagePixelFormat.Bgra32,
            "bgr" => ImagePixelFormat.Bgr24,
            _ => ImagePixelFormat.Rgb24,
        };
        Sample[] ReadSamples(string path) => File.ReadLines(path).Select(line =>
        {
            var fields = line.Split('\t');
            byte[] bytes = File.ReadAllBytes(fields[1]);
            string digest = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
            if (digest != fields[0])
                throw new InvalidDataException($"Hash mismatch: {fields[1]}");
            var source = preload ? SkiaImageDecoder.Decode(bytes, format, Limits) : null;
            return new Sample(digest, fields[1], int.Parse(fields[2]), bytes, source);
        }).ToArray();

        Sample[] samples = ReadSamples(args[0]);
        int maxPixels = samples.Max(s => s.Pixels);
#if COMPARE_IMAGESHARP
        if (stage == "verify-references")
        {
            VerifyReferences(samples, output, maxPixels);
            return 0;
        }
#endif
        if (stage == "verify-operations")
        {
            VerifyOperations(samples, output, maxPixels, size);
            return 0;
        }
        if (stage == "verify")
        {
            Verify(samples, output, maxPixels, size);
            return 0;
        }
        Sample[] warmup = ReadSamples(args[0] + ".warm");
        maxPixels = Math.Max(maxPixels, warmup.Max(s => s.Pixels));
        using Process process = Process.GetCurrentProcess();
        int[] processors = pinWorkers ? WorkerProcessors(process, workers) : [];
        var timings = new Measurement[samples.Length];
        var clock = Stopwatch.StartNew();
        var scratch = Enumerable.Range(0, workers).Select(_ => new Worker(size, maxPixels)).ToArray();
        long first = Stopwatch.GetTimestamp();
        Execute(scratch[0], warmup[0], stage, size);
        double firstMs = Stopwatch.GetElapsedTime(first).TotalMilliseconds;
        for (int i = 0; i < Math.Max(24, workers); i++)
            Execute(scratch[i % workers], warmup[i % warmup.Length], stage, size);

        int next = -1;
        using var start = new ManualResetEventSlim();
        using var ready = new CountdownEvent(workers);
        var threads = Enumerable.Range(0, workers).Select(worker => new Thread(() =>
        {
            if (pinWorkers)
            {
                // Dedicated threads exit after this batch. Never bind a managed pool thread.
                nuint mask = (nuint)1 << processors[worker];
                if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0)
                    throw new System.ComponentModel.Win32Exception(Marshal.GetLastPInvokeError());
            }
            ready.Signal();
            start.Wait();
            while (true)
            {
                int index = Interlocked.Increment(ref next);
                if (index >= samples.Length)
                    break;
                long begin = Stopwatch.GetTimestamp();
                int checksum = Execute(scratch[worker], samples[index], stage, size);
                timings[index] = new(begin, Stopwatch.GetTimestamp(), worker, checksum);
            }
        })).ToArray();
        foreach (var thread in threads)
            thread.Start();
        ready.Wait();
        var startupMs = clock.Elapsed.TotalMilliseconds;
        int[] collections = [GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2)];
        var cpu = process.TotalProcessorTime;
        long allocation = GC.GetTotalAllocatedBytes(true);
        long origin = Stopwatch.GetTimestamp();
        start.Set();
        foreach (var thread in threads)
            thread.Join();
        double elapsed = Stopwatch.GetElapsedTime(origin).TotalMilliseconds;
        long allocated = GC.GetTotalAllocatedBytes(true) - allocation;
        double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
        long peak = process.PeakWorkingSet64;
        for (int i = 0; i < collections.Length; i++)
            collections[i] = GC.CollectionCount(i) - collections[i];
        foreach (var worker in scratch)
            worker.Reference?.Dispose();
        using var writer = new StreamWriter(output);
        writer.WriteLine("sha256,worker,start_ms,latency_ms,checksum");
        for (int i = 0; i < samples.Length; i++)
        {
            var row = timings[i];
            writer.WriteLine($"{samples[i].Id},{row.Worker},{Stopwatch.GetElapsedTime(origin, row.Start).TotalMilliseconds},{Stopwatch.GetElapsedTime(row.Start, row.Finish).TotalMilliseconds},{row.Checksum}");
        }
        Console.WriteLine("elapsed_ms,cpu_ms,bytes,peak_bytes,gen0,gen1,gen2,first_ms,warmup_ms,avx2,avx512,runtime");
        Console.WriteLine($"{elapsed},{cpuMs},{allocated},{peak},{collections[0]},{collections[1]},{collections[2]},{firstMs},{startupMs},{Avx2.IsSupported},{Avx512F.IsSupported},{Environment.Version}");
        return 0;
    }

    private static int[] WorkerProcessors(Process process, int workers)
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Worker affinity comparison requires Windows.");
        nuint allowed = (nuint)process.ProcessorAffinity;
        int[] processors = Enumerable.Range(0, IntPtr.Size * 8)
            .Where(cpu => (allowed & ((nuint)1 << cpu)) != 0).ToArray();
        if (workers > processors.Length)
            throw new ArgumentOutOfRangeException(nameof(workers), "Expected one allowed processor per worker.");
        return processors;
    }

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentThread();

    [LibraryImport("kernel32.dll", SetLastError = true)]
    private static partial nuint SetThreadAffinityMask(nint thread, nuint mask);

    private static int Execute(Worker worker, Sample sample, string stage, int size)
    {
        switch (stage)
        {
#if COMPARE_IMAGESHARP
            case "imagesharp":
                using (var decodedImage = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgba32>(
                    SingleThread, sample.Encoded))
                    return decodedImage[0, 0].R;
#endif
            case "native":
            case "planar":
                worker.Reference ??= new TurboReference(worker.Pixels.Length, stage == "planar");
                return worker.Reference.Decode(sample.Encoded, worker.Pixels);
            case "owned":
                return ImageDecoder.Decode(TurboJpegImageDecoder.Instance, sample.Encoded,
                    ImagePixelFormat.Rgba32, Limits).Pixels.Span[0];
            case "file":
                return ImageDecoder.Decode(TurboJpegImageDecoder.Instance, sample.Path,
                    ImagePixelFormat.Rgba32, Limits).Pixels.Span[0];
            case "memory-stream":
                using (var input = new MemoryStream(sample.Encoded, writable: false))
                    return TurboJpegImageDecoder.DecodeInto(input, worker.Pixels, out _, options: Limits).Pixels[0];
            case "turbo":
                return TurboJpegImageDecoder.DecodeInto(sample.Encoded, worker.Pixels, out _, options: Limits).Pixels[0];
            case "skia":
                return SkiaImageDecoder.DecodeInto(sample.Encoded, worker.Pixels, ImagePixelFormat.Rgba32, Limits).Pixels[0];
            case "full":
            case "scaled":
                TurboJpegImageDecoder.DecodeToNchw(sample.Encoded, worker.Tensor, size, size, stage == "scaled", options: Limits);
                break;
            case "stream":
                using (var stream = File.OpenRead(sample.Path))
                    TurboJpegImageDecoder.DecodeToNchw(stream, worker.Tensor, size, size, options: Limits);
                break;
            case "skia-full":
                SkiaImageDecoder.DecodeToNchw(sample.Encoded, worker.Pixels, worker.Tensor, size, size, options: Limits);
                break;
            case "yolo-full":
            case "yolo":
                var rgb = stage == "yolo" ? sample.Source!.View :
                    TurboJpegImageDecoder.DecodeInto(sample.Encoded, worker.Pixels, out _, ImagePixelFormat.Rgb24, Limits);
                var image = new YoloImage(rgb.Pixels, rgb.Width, rgb.Height, rgb.StrideBytes);
                worker.Yolo.Prepare(in image, size, worker.Tensor, default);
                break;
            case "rgb":
            case "rgba":
            case "bgra":
            case "bgr":
                ImageTensorConverter.LetterboxToNchw(sample.Source!.View, worker.Tensor, size, size);
                break;
            case "split":
                ImageProcessor.Letterbox(sample.Source!.View, worker.Resized, size * 3, size, size, 114);
                var resized = new ImageView(worker.Resized, size, size, size * 3, ImagePixelFormat.Rgb24);
                ImageTensorConverter.ToNchw(in resized, worker.Tensor);
                break;
            case "to-nchw":
                ImageTensorConverter.ToNchw(sample.Source!.View, worker.Tensor);
                return BitConverter.SingleToInt32Bits(worker.Tensor[sample.Pixels / 2]);
            case "letterbox":
                ImageProcessor.Letterbox(sample.Source!.View, worker.Resized, size * 3, size, size, 114);
                return worker.Resized[(size * size / 2 + size / 2) * 3];
            case "gray":
                ImageConverter.Convert(sample.Source!.View, worker.Pixels, sample.Source.Width, ImagePixelFormat.Gray8);
                return worker.Pixels[0];
            case "nearest":
            case "bilinear":
                ImageResizer.Resize(sample.Source!.View, worker.Resized, size * 3, size, size,
                    stage == "nearest" ? ImageResizeMode.Nearest : ImageResizeMode.Bilinear);
                return worker.Resized[0];
            case "convert":
                ImageConverter.Convert(sample.Source!.View, worker.Pixels, sample.Source.Width * 3, ImagePixelFormat.Rgb24);
                return worker.Pixels[0];
            case "crop":
                ImageProcessor.Crop(sample.Source!.View, worker.Pixels, 0, 0,
                    Math.Max(1, sample.Source.Width / 2), Math.Max(1, sample.Source.Height / 2));
                return worker.Pixels[0];
            default:
                throw new ArgumentException($"Unknown stage {stage}");
        }
        return BitConverter.SingleToInt32Bits(worker.Tensor[size * size / 2 + size / 2]);
    }

    private static string Hash(ReadOnlySpan<float> values) =>
        Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values))).ToLowerInvariant();

#if COMPARE_IMAGESHARP
    private static void VerifyReferences(Sample[] samples, string output, int maxPixels)
    {
        byte[] pixels = new byte[maxPixels * 4];
        byte[] original = new byte[pixels.Length];
        using var native = new TurboReference(pixels.Length, false);
        using var planar = new TurboReference(pixels.Length, true);
        using var writer = new StreamWriter(output);
        writer.WriteLine("sha256,rgba_sha256,native_sha256,planar_sha256,imagesharp_sha256,rgb_count,absolute,squared,maximum");
        foreach (var sample in samples)
        {
            var actual = pixels.AsSpan(0, sample.Pixels * 4);
            var decoded = TurboJpegImageDecoder.DecodeInto(sample.Encoded, actual, out _, options: Limits);
            decoded.Pixels.CopyTo(original);
            string expected = Convert.ToHexString(SHA256.HashData(decoded.Pixels));
            native.Decode(sample.Encoded, actual);
            string directHash = Convert.ToHexString(SHA256.HashData(actual));
            planar.Decode(sample.Encoded, actual);
            string planarHash = Convert.ToHexString(SHA256.HashData(actual));
            using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgba32>(
                SingleThread, sample.Encoded);
            if (image.Width != decoded.Width || image.Height != decoded.Height)
                throw new InvalidDataException($"ImageSharp size mismatch: {sample.Id}");
            image.CopyPixelDataTo(actual);
            string sharpHash = Convert.ToHexString(SHA256.HashData(actual));
            long absolute = 0, squared = 0;
            int maximum = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                if ((i & 3) == 3)
                {
                    if (actual[i] != original[i])
                        throw new InvalidDataException($"Unexpected JPEG alpha: {sample.Id}");
                    continue;
                }
                int error = Math.Abs(actual[i] - original[i]);
                absolute += error;
                squared += error * error;
                maximum = Math.Max(maximum, error);
            }
            writer.WriteLine($"{sample.Id},{expected},{directHash},{planarHash},{sharpHash},{sample.Pixels * 3},{absolute},{squared},{maximum}");
        }
    }
#endif

    private static void VerifyOperations(Sample[] samples, string output, int maxPixels, int size)
    {
        var scratch = new Worker(size, maxPixels);
        using var writer = new StreamWriter(output);
        writer.WriteLine("sha256,rgb_sha256,gray_sha256,nearest_sha256");
        foreach (var sample in samples)
        {
            var rgba = SkiaImageDecoder.Decode(sample.Encoded, ImagePixelFormat.Rgba32, Limits);
            var rgb = ImageConverter.Convert(rgba.View, ImagePixelFormat.Rgb24);
            ImageConverter.Convert(rgb.View, scratch.Pixels, rgb.Width, ImagePixelFormat.Gray8);
            ImageResizer.Resize(rgb.View, scratch.Resized, size * 3, size, size, ImageResizeMode.Nearest);
            string rgbHash = Convert.ToHexString(SHA256.HashData(rgb.Pixels.Span));
            string grayHash = Convert.ToHexString(SHA256.HashData(scratch.Pixels.AsSpan(0, sample.Pixels)));
            string nearestHash = Convert.ToHexString(SHA256.HashData(scratch.Resized));
            writer.WriteLine($"{sample.Id},{rgbHash},{grayHash},{nearestHash}");
        }
    }

    private static void Verify(Sample[] samples, string output, int maxPixels, int size)
    {
        var worker = new Worker(size, maxPixels);
        float[] reference = new float[worker.Tensor.Length];
        using var writer = new StreamWriter(output);
        writer.WriteLine("sha256,width,height,turbo,rgba_sha256,nchw_sha256,yolo_sha256,scaled,scaled_count,scaled_absolute,scaled_squared,scaled_max,scaled_ssim");
        foreach (var sample in samples)
        {
            var expected = SkiaImageDecoder.Decode(sample.Encoded, ImagePixelFormat.Rgba32, Limits);
            var decoded = TurboJpegImageDecoder.DecodeInto(sample.Encoded, worker.Pixels, out bool usedTurbo, options: Limits);
            if (decoded.Width != expected.Width || decoded.Height != expected.Height ||
                decoded.Format != expected.Format || !decoded.Pixels.SequenceEqual(expected.Pixels.Span))
                throw new InvalidDataException($"RGBA mismatch: {sample.Id}");
            string rgbaHash = Convert.ToHexString(SHA256.HashData(decoded.Pixels)).ToLowerInvariant();
            var rgb = ImageConverter.Convert(expected.View, ImagePixelFormat.Rgb24);
            var resized = ImageProcessor.Letterbox(rgb.View, size, size, 114);
            ImageTensorConverter.ToNchw(resized.Image.View, reference);
            var full = TurboJpegImageDecoder.DecodeToNchw(sample.Encoded, worker.Tensor, size, size, options: Limits);
            if (full.Layout != resized.Layout || !worker.Tensor.AsSpan().SequenceEqual(reference))
                throw new InvalidDataException($"Tensor mismatch: {sample.Id}");
            var nchwHash = Hash(worker.Tensor);
            var scaled = TurboJpegImageDecoder.DecodeToNchw(sample.Encoded, worker.Tensor, size, size, true, options: Limits);
            if (scaled.Layout != full.Layout)
                throw new InvalidDataException($"Coordinate mismatch: {sample.Id}");
            string errors = scaled.IsScaled ? Compare(reference, worker.Tensor, full.Layout) : "0,0,0,0,1";
            string yoloHash = "";
            if (rgb.Width <= 4096 && rgb.Height <= 4096 && rgb.Pixels.Length <= 16 * 1024 * 1024)
            {
                Execute(worker, sample, "yolo-full", size);
                yoloHash = Hash(worker.Tensor);
            }
            writer.WriteLine($"{sample.Id},{decoded.Width},{decoded.Height},{usedTurbo},{rgbaHash},{nchwHash},{yoloHash},{scaled.IsScaled},{errors}");
        }
    }

    // Non-overlapping 8x8 windows per channel, population variances, no letterbox pixels.
    private static string Compare(float[] reference, float[] actual, ImageLetterboxLayout layout)
    {
        double absolute = 0, squared = 0, maximum = 0, ssim = 0;
        int windows = 0, count = 0;
        const double c1 = 2.55 * 2.55, c2 = 7.65 * 7.65;
        for (int c = 0; c < 3; c++)
        for (int y = 0; y < layout.ContentHeight; y += 8)
        for (int x = 0; x < layout.ContentWidth; x += 8)
        {
            double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
            int n = 0;
            for (int j = y; j < Math.Min(y + 8, layout.ContentHeight); j++)
            for (int i = x; i < Math.Min(x + 8, layout.ContentWidth); i++)
            {
                int k = (c * layout.Height + layout.Top + j) * layout.Width + layout.Left + i;
                double u = Math.Round(reference[k] * 255d), v = Math.Round(actual[k] * 255d);
                double delta = Math.Abs(u - v);
                absolute += delta;
                squared += delta * delta;
                maximum = Math.Max(maximum, delta);
                a += u;
                b += v;
                aa += u * u;
                bb += v * v;
                ab += u * v;
                n++;
            }
            count += n;
            a /= n;
            b /= n;
            ssim += (2 * a * b + c1) * (2 * (ab / n - a * b) + c2)
                / ((a * a + b * b + c1) * (aa / n - a * a + bb / n - b * b + c2));
            windows++;
        }
        return $"{count},{absolute},{squared},{maximum},{ssim / windows}";
    }
}
