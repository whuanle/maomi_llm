using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Image;

internal static class TurboJpegVerification
{
    internal static int Run(string directory, string output)
    {
        string[] paths = Directory.GetFiles(directory, "*", SearchOption.AllDirectories)
            .Where(p => Path.GetExtension(p).ToLowerInvariant() is ".jpg" or ".jpeg" or ".png")
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase).ToArray();
        if (paths.Length == 0)
            throw new InvalidDataException("No image files found.");
        int turbo = 0;
        int mismatches = 0;
        string[] rows = new string[paths.Length];
        Parallel.For(0, paths.Length, new ParallelOptions { MaxDegreeOfParallelism = 6 },
            () => (skia: new byte[1024 * 1024], candidate: new byte[1024 * 1024],
                tensor: new float[640 * 640 * 3]),
            (i, _, buffers) =>
            {
                byte[] input = File.ReadAllBytes(paths[i]);
                var baseline = SkiaImageDecoder.DecodeInto(input, buffers.skia, ImagePixelFormat.Rgba32);
                var image = TurboJpegImageDecoder.DecodeInto(input, buffers.candidate, out bool native);
                if (native)
                    Interlocked.Increment(ref turbo);
                if (baseline.Width != image.Width || baseline.Height != image.Height ||
                    !baseline.Pixels.SequenceEqual(image.Pixels))
                    Interlocked.Increment(ref mismatches);
                ImageTensorConverter.LetterboxToNchw(in image, buffers.tensor, 640, 640);
                string tensor = Hash(MemoryMarshal.AsBytes(buffers.tensor.AsSpan()));
                rows[i] = $"{i},{image.Width},{image.Height},{native},{Hash(baseline.Pixels)},{Hash(image.Pixels)},{tensor}";
                return buffers;
            }, _ => { });
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
        File.WriteAllLines(output, rows);
        Console.WriteLine($"Images={paths.Length}, TurboJPEG={turbo}, Skia fallback={paths.Length - turbo}, RGBA mismatches={mismatches}");
        return mismatches == 0 && turbo > 0 ? 0 : 1;
    }

    private static string Hash(ReadOnlySpan<byte> data) => Convert.ToHexString(SHA256.HashData(data));
}
