using System.Buffers;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal sealed class FfmpegFrameConverter : IDisposable
{
    private const int BilinearScale = 2;
    private readonly FfmpegGeometryPlan _plan;
    private readonly int _maximumFrameBytes;
    private readonly IFfmpegVideoPhaseObserver? _phaseObserver;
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

    internal unsafe YoloVideoFrame Convert(
        AvFrameHandle frameHandle,
        FfmpegPtsResult? timestamp,
        long sequenceNumber,
        long connectionEpoch)
    {
        bool acquired = false;
        long convertStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
        try
        {
            frameHandle.DangerousAddRef(ref acquired);
            AvFrame* frame = (AvFrame*)frameHandle.DangerousGetHandle();
            ValidateFrame(frame);
            SwsContextHandle scaleContext = GetScaleContext(frame->Format);

            long pixelExtent = _plan.Geometry.PixelExtentBytes;
            if (pixelExtent <= 0 || pixelExtent > _maximumFrameBytes)
                throw new FfmpegVideoException(
                    0, YoloVideoSourceError.LimitExceeded, false);
            FfmpegExactMemoryOwner finalOwner = FfmpegExactMemoryOwner.Rent(
                checked((int)pixelExtent));
            bool finalOwnershipTransferred = false;
            try
            {
                int unrotatedLength = checked(
                    _plan.UnrotatedWidth * _plan.UnrotatedHeight * 3);
                bool rotated = _plan.Geometry.RotationDegrees != 0;
                FfmpegExactMemoryOwner? intermediateOwner = rotated
                    ? FfmpegExactMemoryOwner.Rent(unrotatedLength)
                    : null;
                try
                {
                    Memory<byte> scaleDestination = rotated
                        ? intermediateOwner!.Memory
                        : finalOwner.Memory;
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

                    var info = new YoloVideoFrameInfo(
                        sequenceNumber,
                        connectionEpoch,
                        timestamp is null ? null : new YoloVideoTimestamp(
                            timestamp.RawValue,
                            timestamp.EpochValue,
                            timestamp.TimeBaseNumerator,
                            timestamp.TimeBaseDenominator),
                        Stopwatch.GetTimestamp(),
                        _plan.Geometry);
                    YoloVideoFrame converted = YoloVideoFrame.CreateOwned(
                        info,
                        finalOwner,
                        checked((int)pixelExtent));
                    finalOwnershipTransferred = true;
                    if (_phaseObserver is IFfmpegVideoPhaseObserver observer)
                        observer.ConvertCompleted(
                            sequenceNumber,
                            Stopwatch.GetElapsedTime(
                                convertStarted, Stopwatch.GetTimestamp()).Ticks);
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

    public void Dispose() => Interlocked.Exchange(ref _scaleContext, null)?.Dispose();

    private unsafe void ValidateFrame(AvFrame* frame)
    {
        if (frame->Width != _plan.Geometry.EncodedWidth ||
            frame->Height != _plan.Geometry.EncodedHeight)
        {
            throw new FfmpegVideoException(
                0, YoloVideoSourceError.UnsupportedFormatChange, false);
        }
        if ((frame->Flags & FfmpegAbiConstants.AvFrameFlagCorrupt) != 0)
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
        {
            if (_sourceFormat != sourceFormat)
            {
                throw new FfmpegVideoException(
                    0, YoloVideoSourceError.UnsupportedFormatChange, false);
            }
            return existing;
        }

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
        if (sourceData[0] is null || sourceStride[0] == 0)
            throw new FfmpegVideoException(0, YoloVideoSourceError.DecodeError, false);

        using MemoryHandle pin = destination.Pin();
        byte* destinationPlane = (byte*)pin.Pointer;
        byte*[] destinationData = [destinationPlane, null, null, null, null, null, null, null];
        int* destinationStride = stackalloc int[8];
        destinationStride[0] = checked(_plan.UnrotatedWidth * 3);

        fixed (byte** data = destinationData)
        {
            int scaled = SwScaleNative.Scale(
                scaleContext,
                sourceData,
                sourceStride,
                0,
                _plan.Geometry.EncodedHeight,
                data,
                destinationStride);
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
