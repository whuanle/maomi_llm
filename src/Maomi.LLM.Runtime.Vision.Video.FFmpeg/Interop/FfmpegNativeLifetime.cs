namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal sealed class FfmpegNativeLifetime : IDisposable
{
    private int disposed;

    private FfmpegNativeLifetime()
    {
    }

    internal static FfmpegNativeLifetime Create() => new();

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) == 0)
            FfmpegNativeLibrary.ReleaseLifetime();
    }
}
