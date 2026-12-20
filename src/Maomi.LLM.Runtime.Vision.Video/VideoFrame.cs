using System.Buffers;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

public sealed class YoloVideoFrame : IDisposable
{
    private const long MaximumFrameBytes = 16L << 20;
    private IMemoryOwner<byte>? _owner;

    private YoloVideoFrame(
        YoloVideoFrameInfo info,
        IMemoryOwner<byte> owner,
        long length)
    {
        Info = info;
        _owner = owner;
        Length = length;
    }

    public YoloVideoFrameInfo Info { get; }

    public ReadOnlyMemory<byte> Pixels
    {
        get
        {
            IMemoryOwner<byte>? owner = Volatile.Read(ref _owner);
            return owner is null ? ReadOnlyMemory<byte>.Empty : owner.Memory;
        }
    }

    public long Length { get; }

    public ImageView GetImageView()
    {
        IMemoryOwner<byte> owner = Volatile.Read(ref _owner)
            ?? throw new ObjectDisposedException(nameof(YoloVideoFrame));
        YoloVideoGeometry geometry = Info.Geometry;
        return new ImageView(
            owner.Memory.Span,
            geometry.DecodedWidth,
            geometry.DecodedHeight,
            geometry.StrideBytes,
            ImagePixelFormat.Rgb24);
    }

    public static YoloVideoFrame CreateOwned(
        YoloVideoFrameInfo info,
        IMemoryOwner<byte> owner,
        int pixelLength)
    {
        ArgumentNullException.ThrowIfNull(owner);

        try
        {
            long extent = ValidateInfo(info);
            if (pixelLength != extent)
                throw new ArgumentException(
                    "Pixel length must exactly match the video frame extent.",
                    nameof(pixelLength));
            if (owner.Memory.Length != pixelLength)
                throw new ArgumentException(
                    "Owner memory length must exactly match the requested pixel length.",
                    nameof(owner));

            return new YoloVideoFrame(info, owner, pixelLength);
        }
        catch
        {
            owner.Dispose();
            throw;
        }
    }

    public void Dispose() => Interlocked.Exchange(ref _owner, null)?.Dispose();

    private static long ValidateInfo(YoloVideoFrameInfo info)
    {
        ValidateTimestamp(info.PresentationTimestamp);
        YoloVideoGeometry geometry = info.Geometry;
        ValidateDimension(geometry.EncodedWidth, nameof(YoloVideoGeometry.EncodedWidth));
        ValidateDimension(geometry.EncodedHeight, nameof(YoloVideoGeometry.EncodedHeight));
        ValidateDimension(geometry.DisplayWidth, nameof(YoloVideoGeometry.DisplayWidth));
        ValidateDimension(geometry.DisplayHeight, nameof(YoloVideoGeometry.DisplayHeight));
        ValidateDimension(geometry.DecodedWidth, nameof(YoloVideoGeometry.DecodedWidth));
        ValidateDimension(geometry.DecodedHeight, nameof(YoloVideoGeometry.DecodedHeight));

        long rowBytes = (long)geometry.DecodedWidth * (int)YoloPixelFormat.Rgb24;
        if (geometry.StrideBytes < rowBytes)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.StrideBytes));

        long extent = geometry.PixelExtentBytes;
        if (extent > MaximumFrameBytes)
            throw new ArgumentOutOfRangeException(
                nameof(info),
                $"Video frame extent must be no greater than {MaximumFrameBytes} bytes.");
        if (geometry.SampleAspectRatioNumerator <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.SampleAspectRatioNumerator));
        if (geometry.SampleAspectRatioDenominator <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.SampleAspectRatioDenominator));
        if (geometry.RotationDegrees is not (0 or 90 or 180 or 270))
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.RotationDegrees));

        return extent;
    }

    private static void ValidateTimestamp(YoloVideoTimestamp? presentationTimestamp)
    {
        if (presentationTimestamp is not YoloVideoTimestamp timestamp)
            return;
        if (timestamp.EpochValue < 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoTimestamp.EpochValue));
        if (timestamp.TimeBaseNumerator <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoTimestamp.TimeBaseNumerator));
        if (timestamp.TimeBaseDenominator <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoTimestamp.TimeBaseDenominator));
    }

    private static void ValidateDimension(int value, string parameterName)
    {
        if (value is <= 0 or > 4096)
            throw new ArgumentOutOfRangeException(
                parameterName,
                $"{parameterName} must be in 1..4096.");
    }
}
