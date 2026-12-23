using System.Diagnostics;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal sealed class FfmpegFrameConverter : IDisposable
{
    private const int BilinearScale = 2;
    private readonly FfmpegGeometryPlan _plan;
    private readonly int _maximumFrameBytes;
    private readonly IFfmpegVideoPhaseObserver? _phaseObserver;
    private readonly FfmpegFramePool _pool = new();
    private SwsContextHandle? _scaleContext;
    private int _sourceFormat;

    internal FfmpegFrameConverter(
        FfmpegGeometryPlan plan,
        long maximumFrameBytes,
        IFfmpegVideoPhaseObserver? phaseObserver = null)
    {
        _plan = plan;
        _maximumFrameBytes = checked((int)maximumFrameBytes);
        _phaseObserver = phaseObserver;
    }

    // The source holds the decoded AVFrame across admission and conversion.
    internal unsafe YoloVideoGeometry SelectGeometry(
        AvFrameHandle frameHandle, in YoloVideoGeometry requested)
    {
        var frame = (AvFrame*)frameHandle.DangerousGetHandle();
        return FfmpegYuv420Sampler.Supports(frame, _plan.Geometry, requested)
            ? requested : _plan.Geometry;
    }

    internal unsafe YoloVideoFrame Convert(
        AvFrameHandle frameHandle,
        in YoloVideoFrameInfo decoded)
    {
        bool acquired = false;
        long convertStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
        try
        {
            frameHandle.DangerousAddRef(ref acquired);
            AvFrame* frame = (AvFrame*)frameHandle.DangerousGetHandle();
            SwsContextHandle scaleContext = GetScaleContext(frame->Format);

            bool sampled = decoded.Geometry != _plan.Geometry;
            if (sampled && !FfmpegYuv420Sampler.Supports(frame, _plan.Geometry, decoded.Geometry))
                throw new FfmpegVideoException(0, YoloVideoSourceError.UnsupportedFormatChange, false);
            long pixelExtent = decoded.Geometry.PixelExtentBytes;
            if (pixelExtent <= 0 || pixelExtent > _maximumFrameBytes)
                throw new FfmpegVideoException(
                    0, YoloVideoSourceError.LimitExceeded, false);
            FfmpegExactMemoryOwner finalOwner = FfmpegExactMemoryOwner.Rent(
                checked((int)pixelExtent), _pool);
            bool finalOwnershipTransferred = false;
            try
            {
                int unrotatedLength = checked(
                    _plan.UnrotatedWidth * _plan.UnrotatedHeight * 3);
                bool rotated = _plan.Geometry.RotationDegrees != 0;
                FfmpegExactMemoryOwner? intermediateOwner = rotated
                    ? FfmpegExactMemoryOwner.Rent(unrotatedLength, _pool)
                    : null;
                try
                {
                    Memory<byte> scaleDestination = rotated
                        ? intermediateOwner!.Memory
                        : finalOwner.Memory;
                    if (sampled)
                        FfmpegYuv420Sampler.Convert(frame, scaleDestination.Span);
                    else
                        Scale(frame, scaleContext, scaleDestination);
                    if (rotated)
                    {
                        Rotate(
                            intermediateOwner!.Memory.Span,
                            finalOwner.Memory.Span,
                            _plan.UnrotatedWidth,
                            _plan.UnrotatedHeight,
                            _plan.Geometry.DecodedWidth,
                            _plan.Geometry.DecodedHeight,
                            _plan.Geometry.RotationDegrees);
                    }

                    var info = decoded with { MonotonicArrivalTicks = Stopwatch.GetTimestamp() };
                    YoloVideoFrame converted = YoloVideoFrame.CreateOwned(
                        info,
                        finalOwner,
                        checked((int)pixelExtent));
                    if (_phaseObserver is IFfmpegVideoPhaseObserver observer)
                        observer.ConvertCompleted(
                            info.SequenceNumber,
                            Stopwatch.GetElapsedTime(
                                convertStarted, Stopwatch.GetTimestamp()).Ticks);
                    finalOwnershipTransferred = true;
                    return converted;
                }
                finally
                {
                    intermediateOwner?.Dispose();
                }
            }
            finally
            {
                if (!finalOwnershipTransferred)
                    finalOwner.Dispose();
            }
        }
        finally
        {
            if (acquired)
                frameHandle.DangerousRelease();
        }
    }

    public void Dispose()
    {
        _pool.Dispose();
        Interlocked.Exchange(ref _scaleContext, null)?.Dispose();
    }

    internal unsafe void ValidateFrame(AvFrame* frame)
    {
        if (frame->Width != _plan.Geometry.EncodedWidth ||
            frame->Height != _plan.Geometry.EncodedHeight)
        {
            throw new FfmpegVideoException(
                0, YoloVideoSourceError.UnsupportedFormatChange, false);
        }
        if ((frame->Flags & FfmpegAbiConstants.AvFrameFlagCorrupt) != 0)
            throw new FfmpegVideoException(0, YoloVideoSourceError.DecodeError, false);
        if (_scaleContext is not null && frame->Format != _sourceFormat)
            throw new FfmpegVideoException(0, YoloVideoSourceError.UnsupportedFormatChange, false);
        if (((byte**)frame)[0] is null || ((int*)frame->LineSize)[0] == 0)
            throw new FfmpegVideoException(0, YoloVideoSourceError.DecodeError, false);
        if (frame->Format < 0)
            throw new FfmpegVideoException(0, YoloVideoSourceError.FormatError, false);
        if (frame->SampleAspectRatio.Num > 0 && frame->SampleAspectRatio.Den > 0 &&
            (frame->SampleAspectRatio.Num !=
                _plan.Geometry.SampleAspectRatioNumerator ||
             frame->SampleAspectRatio.Den !=
                _plan.Geometry.SampleAspectRatioDenominator))
        {
            throw new FfmpegVideoException(
                0, YoloVideoSourceError.UnsupportedFormatChange, false);
        }
    }

    private unsafe SwsContextHandle GetScaleContext(int sourceFormat)
    {
        if (_scaleContext is SwsContextHandle existing)
            return existing;

        nint pointer = SwScaleNative.GetContext(
            _plan.Geometry.EncodedWidth,
            _plan.Geometry.EncodedHeight,
            sourceFormat,
            _plan.UnrotatedWidth,
            _plan.UnrotatedHeight,
            (int)AvPixelFormat.Rgb24,
            BilinearScale,
            0,
            0,
            null);
        if (pointer == 0)
            throw new FfmpegVideoException(
                0, YoloVideoSourceError.LimitExceeded, false);
        _sourceFormat = sourceFormat;
        _scaleContext = SwsContextHandle.FromOwned(pointer);
        return _scaleContext;
    }

    private unsafe void Scale(
        AvFrame* frame,
        SwsContextHandle scaleContext,
        Memory<byte> destination)
    {
        byte** sourceData = (byte**)frame;
        int* sourceStride = (int*)((byte*)frame + FfmpegAbiConstants.AvFrameLinesizeOffset);
        byte** destinationData = stackalloc byte*[8];
        int* destinationStride = stackalloc int[8];
        new Span<nint>(destinationData, 8).Clear();
        new Span<int>(destinationStride, 8).Clear();
        destinationStride[0] = checked(_plan.UnrotatedWidth * 3);
        fixed (byte* destinationPlane = destination.Span)
        {
            destinationData[0] = destinationPlane;
            int scaled = SwScaleNative.Scale(
                scaleContext, sourceData, sourceStride, 0, _plan.Geometry.EncodedHeight,
                destinationData, destinationStride);
            if (scaled != _plan.UnrotatedHeight)
            {
                throw new FfmpegVideoException(
                    scaled < 0 ? scaled : 0,
                    YoloVideoSourceError.DecodeError,
                    false);
            }
        }
    }

    internal static void Rotate(
        ReadOnlySpan<byte> source,
        Span<byte> destination,
        int sourceWidth,
        int sourceHeight,
        int destinationWidth,
        int destinationHeight,
        int rotationDegrees)
    {
        for (int y = 0; y < destinationHeight; y++)
        {
            for (int x = 0; x < destinationWidth; x++)
            {
                int sourceX;
                int sourceY;
                switch (rotationDegrees)
                {
                    case 90:
                        sourceX = sourceWidth - 1 - y;
                        sourceY = x;
                        break;
                    case 180:
                        sourceX = sourceWidth - 1 - x;
                        sourceY = sourceHeight - 1 - y;
                        break;
                    case 270:
                        sourceX = y;
                        sourceY = sourceHeight - 1 - x;
                        break;
                    default:
                        throw new FfmpegVideoException(
                            0, YoloVideoSourceError.UnsupportedFormatChange, false);
                }

                int sourceOffset = checked((sourceY * sourceWidth + sourceX) * 3);
                int destinationOffset = checked((y * destinationWidth + x) * 3);
                source.Slice(sourceOffset, 3)
                    .CopyTo(destination.Slice(destinationOffset, 3));
            }
        }
    }
}
