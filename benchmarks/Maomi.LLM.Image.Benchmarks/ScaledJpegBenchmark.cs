using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Image;

internal static class ScaledJpegBenchmark
{
    private const int Size = 640, Plane = Size * Size, Workers = 4;

    internal static int Run(string directory, string output, string mode)
    {
        byte[][] inputs = Directory.GetFiles(directory, "*.jpg").Order(StringComparer.Ordinal)
            .Select(File.ReadAllBytes).ToArray();
        if (inputs.Length == 0)
            throw new InvalidDataException("No JPEG files found.");
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
        if (mode == "compare")
            return Compare(inputs, output);
        if (mode is not ("full" or "scaled"))
            throw new ArgumentException("Expected full, scaled or compare.", nameof(mode));

        bool scale = mode == "scaled";
        var buffers = Enumerable.Range(0, Workers).Select(_ => new float[3 * Plane]).ToArray();
        var result = TurboJpegImageDecoder.DecodeToNchw(inputs[0], buffers[0], Size, Size, scale);
        if (!result.UsedTurboJpeg || result.IsScaled != scale)
            throw new InvalidDataException("The selected native path is unavailable for this input.");
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = Workers };
        long checksum = 0;
        void Batch(int repetitions)
        {
            Parallel.For(0, Workers, parallel, worker =>
            {
                float[] tensor = buffers[worker];
                long sum = 0;
                for (int i = worker; i < inputs.Length * repetitions; i += Workers)
                {
                    var actual = TurboJpegImageDecoder.DecodeToNchw(inputs[i % inputs.Length],
                        tensor, Size, Size, scale);
                    if (actual != result)
                        throw new InvalidDataException("Use one resolution and decoder path per directory.");
                    sum += (int)(tensor[Plane / 2] * 255 + tensor[Plane * 3 / 2] * 255);
                }
                Interlocked.Add(ref checksum, sum);
            });
        }

        const int repetitions = 4;
        Batch(1);
        checksum = 0;
        long before = GC.GetTotalAllocatedBytes(true);
        long start = Stopwatch.GetTimestamp();
        Batch(repetitions);
        double elapsed = Stopwatch.GetElapsedTime(start).TotalSeconds;
        long allocated = GC.GetTotalAllocatedBytes(true) - before;
        using var process = Process.GetCurrentProcess();
        int count = repetitions * inputs.Length;
        var report = new ScaleReport(Environment.Version.ToString(), mode, Workers, count,
            count / elapsed, allocated / (double)count, process.PeakWorkingSet64, checksum, result);
        File.WriteAllText(output, JsonSerializer.Serialize(report, ScaleContext.Default.ScaleReport));
        return 0;
    }

    private static int Compare(byte[][] inputs, string output)
    {
        var full = new float[Plane * 3];
        var scaled = new float[Plane * 3];
        using var writer = new StreamWriter(output);
        writer.WriteLine("index,sourceWidth,sourceHeight,decodedWidth,decodedHeight,contentWidth,contentHeight,mae,rmse,p95,p99,max,over10Pct,fullSha256,scaledSha256");
        for (int i = 0; i < inputs.Length; i++)
        {
            var baseline = TurboJpegImageDecoder.DecodeToNchw(inputs[i], full, Size, Size);
            var actual = TurboJpegImageDecoder.DecodeToNchw(inputs[i], scaled, Size, Size, true);
            var layout = baseline.Layout;
            if (layout != actual.Layout || !actual.UsedTurboJpeg || !actual.IsScaled || baseline.IsScaled)
                throw new InvalidDataException("Unexpected layout or JPEG path.");

            // Compare only the active rectangle. Verify every padding value separately.
            int[] histogram = new int[256];
            long sum = 0, squared = 0;
            for (int j = 0; j < full.Length; j++)
            {
                int x = j % Size, y = j % Plane / Size;
                if (x < layout.Left || x >= layout.Left + layout.ContentWidth ||
                    y < layout.Top || y >= layout.Top + layout.ContentHeight)
                {
                    if (full[j] != scaled[j] || full[j] != 114 * (1f / 255f))
                        throw new InvalidDataException("Letterbox padding mismatch.");
                    continue;
                }
                int error = (int)MathF.Round(MathF.Abs(full[j] - scaled[j]) * 255);
                histogram[error]++;
                sum += error;
                squared += error * error;
            }
            double count = histogram.Sum();
            int Percentile(double fraction)
            {
                int accumulated = 0;
                for (int error = 0; error < histogram.Length; error++)
                    if ((accumulated += histogram[error]) >= count * fraction)
                        return error;
                throw new InvalidDataException();
            }
            writer.WriteLine(FormattableString.Invariant(
                $"{i},{layout.SourceWidth},{layout.SourceHeight},{actual.DecodedWidth},{actual.DecodedHeight},{layout.ContentWidth},{layout.ContentHeight},{sum / count:F6},{Math.Sqrt(squared / count):F6},{Percentile(0.95)},{Percentile(0.99)},{Percentile(1)},{histogram.Skip(11).Sum() * 100 / count:F6},{Hash(full)},{Hash(scaled)}"));
        }
        return 0;
    }

    private static string Hash(float[] values) =>
        Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values.AsSpan())));
}

internal sealed record ScaleReport(string Runtime, string Mode, int Workers, int Count,
    double ImagesPerSecond, double AllocatedBytesPerImage, long PeakWorkingSetBytes,
    long Checksum, TurboJpegTensorResult Decode);

[JsonSerializable(typeof(ScaleReport))]
internal sealed partial class ScaleContext : JsonSerializerContext;
