using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

public sealed record YoloVideoOptions
{
    public YoloVideoMode Mode { get; init; } = YoloVideoMode.Offline;
    public YoloOptions Detection { get; init; } = new();
    public double? TargetFramesPerSecond { get; init; }
    public int MaximumQueuedFrames { get; init; } = 1;
    public long MaximumOwnedBytes { get; init; } = 32L << 20;
    public TimeSpan MaximumFrameAge { get; init; } = TimeSpan.FromMilliseconds(750);

    public YoloVideoOverflowPolicy OverflowPolicy => Mode switch
    {
        YoloVideoMode.Offline => YoloVideoOverflowPolicy.Block,
        YoloVideoMode.Live => YoloVideoOverflowPolicy.DropOldest,
        _ => throw new ArgumentOutOfRangeException(nameof(Mode)),
    };

    internal void Validate()
    {
        if (Mode is not (YoloVideoMode.Offline or YoloVideoMode.Live))
            throw new ArgumentOutOfRangeException(nameof(Mode));
        ArgumentNullException.ThrowIfNull(Detection);
        if (MaximumQueuedFrames is < 1 or int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(MaximumQueuedFrames));
        if (MaximumOwnedBytes < 1)
            throw new ArgumentOutOfRangeException(nameof(MaximumOwnedBytes));
        if (Mode == YoloVideoMode.Live && MaximumFrameAge <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(MaximumFrameAge));
        if (TargetFramesPerSecond is double targetFramesPerSecond &&
            (!double.IsFinite(targetFramesPerSecond) || targetFramesPerSecond <= 0))
            throw new ArgumentOutOfRangeException(nameof(TargetFramesPerSecond));
    }
}
