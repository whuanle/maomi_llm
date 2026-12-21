using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Video;

internal static class VideoImageViewTests
{
    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The test intentionally inspects assembly dependency metadata.")]
    public static void Run()
    {
        YoloVideoFrameInfo info = VideoOwnershipTests.Frame(stride: 8);
        const int pixelLength = 14;
        var owner = new CountingMemoryOwner(pixelLength);
        for (int index = 0; index < owner.Memory.Length; index++)
            owner.Memory.Span[index] = (byte)(index + 1);
        YoloVideoFrame frame = YoloVideoFrame.CreateOwned(info, owner, pixelLength);

        ImageView view = frame.GetImageView();
        Check(view.Format == ImagePixelFormat.Rgb24,
            "Borrowed view uses RGB24.");
        Check(view.Width == info.Geometry.DecodedWidth,
            "Borrowed width matches decoded geometry.");
        Check(view.Height == info.Geometry.DecodedHeight,
            "Borrowed height matches decoded geometry.");
        Check(view.StrideBytes == info.Geometry.StrideBytes,
            "Borrowed stride matches source geometry.");
        Check(view.Pixels.SequenceEqual(frame.Pixels.Span),
            "Borrowed pixels preserve exact bytes.");

        ref byte frameByte = ref MemoryMarshal.GetReference(frame.Pixels.Span);
        ref byte viewByte = ref MemoryMarshal.GetReference(view.Pixels);
        Check(Unsafe.AreSame(ref frameByte, ref viewByte),
            "Borrowed view aliases the owned frame buffer.");

        string[] videoReferences = typeof(YoloVideoSession).Assembly.GetReferencedAssemblies()
            .Select(reference => reference.Name)
            .OfType<string>()
            .ToArray();
        Check(videoReferences.Contains("Maomi.LLM.Image", StringComparer.Ordinal),
            "YoloVideoSession references the managed image core.");
        Check(!videoReferences.Any(reference =>
                reference.Contains("Skia", StringComparison.OrdinalIgnoreCase)),
            "YoloVideoSession has no Skia dependency.");

        frame.Dispose();
        Expect<ObjectDisposedException>(() => frame.GetImageView());
        Check(owner.Disposals == 1,
            "Disposing the frame releases the borrowed owner once.");
        Console.WriteLine("PASS YOLO video ImageView borrowing.");
    }

    private static void Expect<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (Exception error)
        {
            if (error is not TException)
                throw new InvalidOperationException(
                    $"Expected {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
