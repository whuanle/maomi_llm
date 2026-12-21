using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloVideoPhaseObserver :
    IYoloDetectionPhaseObserver,
    IYoloVideoPhaseObserver,
    IFfmpegVideoPhaseObserver
{
    private readonly List<long> _preprocessTicks = [];
    private readonly List<long> _inferenceTicks = [];
    private readonly List<long> _postprocessTicks = [];
    private readonly List<long> _demuxDecodeTicks = [];
    private readonly List<long> _convertTicks = [];
    private readonly List<long> _queueWaitAndAgeTicks = [];
    private readonly List<long> _borrowedTicks = [];

    internal long[] PreprocessTicks => _preprocessTicks.ToArray();
    internal long[] InferenceTicks => _inferenceTicks.ToArray();
    internal long[] PostprocessTicks => _postprocessTicks.ToArray();
    internal long[] DemuxDecodeTicks => _demuxDecodeTicks.ToArray();
    internal long[] ConvertTicks => _convertTicks.ToArray();
    internal long[] QueueWaitAndAgeTicks => _queueWaitAndAgeTicks.ToArray();
    internal long[] BorrowedTicks => _borrowedTicks.ToArray();

    public void PreprocessCompleted(long elapsedTicks) =>
        _preprocessTicks.Add(elapsedTicks);

    public void InferenceCompleted(long elapsedTicks) =>
        _inferenceTicks.Add(elapsedTicks);

    public void PostprocessCompleted(long elapsedTicks) =>
        _postprocessTicks.Add(elapsedTicks);

    public void DecodeCompleted(long sequenceNumber, long elapsedTicks)
    {
        RequireNextSequence(_demuxDecodeTicks, sequenceNumber);
        _demuxDecodeTicks.Add(elapsedTicks);
    }

    public void ConvertCompleted(long sequenceNumber, long elapsedTicks)
    {
        RequireNextSequence(_convertTicks, sequenceNumber);
        _convertTicks.Add(elapsedTicks);
    }

    public void QueueWaitAndAgeAccounted(long sequenceNumber, TimeSpan elapsed)
    {
        RequireNextSequence(_queueWaitAndAgeTicks, sequenceNumber);
        _queueWaitAndAgeTicks.Add(elapsed.Ticks);
    }

    public void BorrowedImageViewCompleted(long sequenceNumber, TimeSpan elapsed)
    {
        RequireNextSequence(_borrowedTicks, sequenceNumber);
        _borrowedTicks.Add(elapsed.Ticks);
    }

    private static void RequireNextSequence(List<long> values, long sequenceNumber)
    {
        if (sequenceNumber != values.Count + 1)
            throw new InvalidOperationException("The phase observer sequence is not contiguous.");
    }
}
