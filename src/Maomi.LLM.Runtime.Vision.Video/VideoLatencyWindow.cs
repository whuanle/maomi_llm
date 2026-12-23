namespace Maomi.LLM.Runtime.Models.Vision.Video;

/// <summary>Nearest-rank latency percentiles for a bounded set of video results.</summary>
public readonly record struct YoloVideoLatency(
    int Samples,
    TimeSpan P50,
    TimeSpan P95,
    TimeSpan P99);

/// <summary>
/// Last 512 emitted frames. Output age starts when the decoded RGB owner was ready locally.
/// It does not include network transport, camera buffering or decoding.
/// </summary>
public readonly record struct YoloVideoLatencyStatistics(
    YoloVideoLatency Queue,
    YoloVideoLatency Processing,
    YoloVideoLatency OutputAge);

internal sealed class VideoLatencyWindow
{
    private const int Capacity = 512;
    private readonly object _gate = new();
    private readonly long[] _queue = new long[Capacity];
    private readonly long[] _processing = new long[Capacity];
    private readonly long[] _age = new long[Capacity];
    private int _position;
    private int _count;

    internal void Add(TimeSpan queue, TimeSpan processing, TimeSpan age)
    {
        lock (_gate)
        {
            _queue[_position] = queue.Ticks;
            _processing[_position] = processing.Ticks;
            _age[_position] = age.Ticks;
            _position = (_position + 1) % Capacity;
            _count = Math.Min(_count + 1, Capacity);
        }
    }

    internal YoloVideoLatencyStatistics Snapshot()
    {
        Span<long> values = stackalloc long[3 * Capacity];
        int count;
        lock (_gate)
        {
            count = _count;
            _queue.AsSpan(0, count).CopyTo(values);
            _processing.AsSpan(0, count).CopyTo(values[count..]);
            _age.AsSpan(0, count).CopyTo(values[(2 * count)..]);
        }
        return new YoloVideoLatencyStatistics(
            Distribution(values[..count]),
            Distribution(values.Slice(count, count)),
            Distribution(values.Slice(2 * count, count)));
    }

    private static YoloVideoLatency Distribution(Span<long> values)
    {
        int count = values.Length;
        if (count == 0)
            return default;
        values.Sort();
        return new YoloVideoLatency(
            count,
            TimeSpan.FromTicks(values[(count * 50 - 1) / 100]),
            TimeSpan.FromTicks(values[(count * 95 - 1) / 100]),
            TimeSpan.FromTicks(values[(count * 99 - 1) / 100]));
    }
}
