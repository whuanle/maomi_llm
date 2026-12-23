using System.Diagnostics;
using System.Runtime.ExceptionServices;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

internal sealed class VideoFrameQueue
{
    private readonly object _gate = new();
    private readonly LinkedList<VideoFrameQueueEntry> _entries = new();
    private readonly YoloVideoOverflowPolicy _overflowPolicy;
    private readonly long _maximumOwnedBytes;
    private readonly long _maximumReadBytes;
    private long _readReservationBytes;
    private readonly int _maximumQueuedFrames;
    private readonly int _maximumOwnedFrames;
    private TaskCompletionSource? _readCapacityWaiter;
    private TaskCompletionSource? _entryWaiter;
    private TaskCompletionSource? _activeWaiter;
    private ExceptionDispatchInfo? _completionError;
    private int _ownedFrames;
    private long _ownedBytes;
    private int _queuedFrames;
    private long _queuedBytes;
    private int _activeFrames;
    private bool _completed;
    private bool _waitForQueuedFrameRelease;

    internal VideoFrameQueue(
        YoloVideoOptions options,
        long readReservationBytes,
        YoloVideoStatisticsAccumulator statistics)
    {
        _overflowPolicy = options.OverflowPolicy;
        _maximumOwnedBytes = options.MaximumOwnedBytes;
        _maximumReadBytes = readReservationBytes;
        _maximumQueuedFrames = options.MaximumQueuedFrames;
        _maximumOwnedFrames = checked(options.MaximumQueuedFrames + 1);
        Statistics = statistics;
    }

    internal YoloVideoStatisticsAccumulator Statistics { get; }

    internal int QueuedFrameCount
    {
        get
        {
            lock (_gate)
                return _queuedFrames;
        }
    }

    internal async ValueTask ReserveReadAsync(
        CancellationToken cancellationToken,
        CancellationToken sourceDisposal = default,
        bool decoded = false,
        long? decodedBytes = null)
    {
        long bytes = decodedBytes ?? _maximumReadBytes;
        if (bytes <= 0 || bytes > _maximumReadBytes)
            throw new ArgumentOutOfRangeException(nameof(decodedBytes));
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Task wait;
            lock (_gate)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (CanReserveReadNoLock(bytes))
                {
                    ReserveNoLock(bytes);
                    if (!decoded && _overflowPolicy == YoloVideoOverflowPolicy.DropOldest &&
                        _activeFrames == 0)
                    {
                        _waitForQueuedFrameRelease = true;
                    }
                    return;
                }

                // A full-size decoder fallback may replace several compact frames.
                // Keep queued frames if the active owner alone prevents admission.
                bool canReplace = decoded
                    ? _ownedBytes - _queuedBytes <= _maximumOwnedBytes - bytes
                    : !_waitForQueuedFrameRelease;
                while (_overflowPolicy == YoloVideoOverflowPolicy.DropOldest &&
                    canReplace && TryTakeOldestFrameNoLock(out VideoFrameQueueEntry oldest))
                {
                    _waitForQueuedFrameRelease = !decoded;
                    try
                    {
                        ReleaseTakenFrameNoLock(oldest.Frame!);
                    }
                    finally
                    {
                        Statistics.Increment(
                            YoloVideoStatistic.FramesDroppedByQueue);
                    }
                    if (!decoded || CanReserveReadNoLock(bytes))
                        break;
                }

                if (CanReserveReadNoLock(bytes))
                {
                    ReserveNoLock(bytes);
                    return;
                }

                _readCapacityWaiter ??= new TaskCompletionSource(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                wait = _readCapacityWaiter.Task;
            }

            if (sourceDisposal.CanBeCanceled)
            {
                using var linked = CancellationTokenSource.CreateLinkedTokenSource(
                    sourceDisposal, cancellationToken);
                await wait.WaitAsync(linked.Token).ConfigureAwait(false);
            }
            else
            {
                await wait.WaitAsync(cancellationToken);
            }
        }
    }

    internal void RefundReadReservation()
    {
        lock (_gate)
        {
            _waitForQueuedFrameRelease = false;
            ReleaseOwnershipNoLock(_readReservationBytes);
            PulseReadWaiterNoLock();
        }
    }

    internal void ExchangeReadReservation(YoloVideoFrame frame)
    {
        lock (_gate)
        {
            long actualBytes = frame.Length;
            _ownedBytes = checked(_ownedBytes - _readReservationBytes + actualBytes);
            Statistics.ReplaceOwnershipBytes(_readReservationBytes, actualBytes);
        }
    }

    internal void RejectReservedFrame(YoloVideoFrame frame)
    {
        try
        {
            frame.Dispose();
        }
        finally
        {
            RefundReadReservation();
        }
    }

    internal void EnqueueReservedFrame(YoloVideoFrame frame)
    {
        lock (_gate)
        {
            if (_completed)
                throw new InvalidOperationException("The video frame queue is already completed.");
            if (_queuedFrames >= _maximumQueuedFrames)
                throw new InvalidOperationException("The video frame queue queued-frame cap was exceeded.");
            _entries.AddLast(new VideoFrameQueueEntry(frame, null));
            _queuedFrames++;
            _queuedBytes = checked(_queuedBytes + frame.Length);
            PulseEntryWaiterNoLock();
        }
    }

    // Reconnects can recur indefinitely while an event consumer is stalled.
    // Bound control messages separately to preserve every transition in order.
    internal async ValueTask WaitForTransitionCapacityAsync(CancellationToken cancellationToken)
    {
        const int maximumTransitions = 32;
        while (true)
        {
            Task wait;
            lock (_gate)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_entries.Count - _queuedFrames < maximumTransitions)
                    return;
                _readCapacityWaiter ??= new TaskCompletionSource(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                wait = _readCapacityWaiter.Task;
            }
            await wait.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    internal void EnqueueTransition(YoloVideoSourceTransition transition)
    {
        lock (_gate)
        {
            if (_completed)
                throw new InvalidOperationException("The video frame queue is already completed.");
            _entries.AddLast(new VideoFrameQueueEntry(null, transition));
            PulseEntryWaiterNoLock();
        }
    }

    internal async ValueTask<VideoFrameQueueEntry?> DequeueAsync(
        CancellationToken cancellationToken)
    {
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Task wait;
            lock (_gate)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_entries.First is LinkedListNode<VideoFrameQueueEntry> first)
                {
                    _entries.RemoveFirst();
                    VideoFrameQueueEntry entry = first.Value;
                    if (entry.Frame is YoloVideoFrame frame)
                    {
                        _queuedFrames--;
                        _queuedBytes = checked(_queuedBytes - frame.Length);
                        _activeFrames++;
                        _waitForQueuedFrameRelease = false;
                    }
                    PulseReadWaiterNoLock();
                    return entry;
                }

                if (_completed)
                {
                    _completionError?.Throw();
                    return null;
                }

                _entryWaiter ??= new TaskCompletionSource(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                wait = _entryWaiter.Task;
            }

            await wait.WaitAsync(cancellationToken);
        }
    }

    internal void ReleaseOwnedFrame(YoloVideoFrame frame)
    {
        try
        {
            frame.Dispose();
        }
        finally
        {
            lock (_gate)
            {
                _waitForQueuedFrameRelease = false;
                ReleaseOwnershipNoLock(frame.Length);
                PulseReadWaiterNoLock();
            }
        }
    }

    internal void ReleaseActiveFrame(YoloVideoFrame frame)
    {
        try
        {
            frame.Dispose();
        }
        finally
        {
            lock (_gate)
            {
                if (_activeFrames <= 0)
                    throw new InvalidOperationException("Video frame active owner count is inconsistent.");
                _activeFrames--;
                ReleaseOwnershipNoLock(frame.Length);
                PulseReadWaiterNoLock();
                if (_activeFrames == 0)
                {
                    TaskCompletionSource? waiter = _activeWaiter;
                    _activeWaiter = null;
                    waiter?.TrySetResult();
                }
            }
        }
    }

    internal int DiscardEpochFrames(long connectionEpoch)
    {
        ExceptionDispatchInfo? failure = null;
        int dropped = 0;
        while (true)
        {
            YoloVideoFrame? frame = null;
            lock (_gate)
            {
                LinkedListNode<VideoFrameQueueEntry>? node = _entries.First;
                while (node is not null &&
                    (node.Value.Frame is null ||
                        node.Value.Frame.Info.ConnectionEpoch != connectionEpoch))
                    node = node.Next;
                if (node is not null)
                {
                    frame = node.Value.Frame!;
                    _entries.Remove(node);
                    _queuedFrames--;
                    _queuedBytes = checked(_queuedBytes - frame.Length);
                }
            }

            if (frame is null)
                break;
            dropped++;
            try
            {
                lock (_gate)
                {
                    try
                    {
                        frame.Dispose();
                    }
                    finally
                    {
                        ReleaseOwnershipNoLock(frame.Length);
                    }
                }
            }
            catch (Exception error)
            {
                failure ??= ExceptionDispatchInfo.Capture(error);
            }
        }

        lock (_gate)
        {
            _waitForQueuedFrameRelease = false;
            PulseReadWaiterNoLock();
        }
        failure?.Throw();
        return dropped;
    }

    internal Task WaitForActiveFramesAsync()
    {
        lock (_gate)
        {
            if (_activeFrames == 0)
                return Task.CompletedTask;
            _activeWaiter ??= new TaskCompletionSource(
                TaskCreationOptions.RunContinuationsAsynchronously);
            return _activeWaiter.Task;
        }
    }

    internal void Complete(Exception? error = null)
    {
        lock (_gate)
        {
            if (_completed)
                return;
            _completed = true;
            if (error is not null)
                _completionError = ExceptionDispatchInfo.Capture(error);
            _entryWaiter?.TrySetResult();
            _entryWaiter = null;
            _readCapacityWaiter?.TrySetResult();
            _readCapacityWaiter = null;
        }
    }

    internal void Drain()
    {
        ExceptionDispatchInfo? failure = null;
        while (true)
        {
            VideoFrameQueueEntry entry;
            lock (_gate)
            {
                if (_entries.First is not LinkedListNode<VideoFrameQueueEntry> node)
                    break;
                _entries.RemoveFirst();
                entry = node.Value;
                if (entry.Frame is YoloVideoFrame frame)
                {
                    _queuedFrames--;
                    _queuedBytes = checked(_queuedBytes - frame.Length);
                }
            }

            if (entry.Frame is YoloVideoFrame ownedFrame)
            {
                try
                {
                    lock (_gate)
                    {
                        try
                        {
                            ownedFrame.Dispose();
                        }
                        finally
                        {
                            ReleaseOwnershipNoLock(ownedFrame.Length);
                        }
                    }
                }
                catch (Exception error)
                {
                    failure ??= ExceptionDispatchInfo.Capture(error);
                }
            }
        }

        lock (_gate)
        {
            _waitForQueuedFrameRelease = false;
            PulseReadWaiterNoLock();
        }
        failure?.Throw();
    }

    internal void AssertEmpty()
    {
        lock (_gate)
        {
            if (_ownedFrames != 0 || _ownedBytes != 0 ||
                _queuedFrames != 0 || _queuedBytes != 0 ||
                _activeFrames != 0 || _entries.Count != 0)
            {
                throw new InvalidOperationException(
                    "Video frame ownership counters are inconsistent after teardown.");
            }
        }

        Statistics.AssertNoOwnership();
    }

    private bool TryTakeOldestFrameNoLock(out VideoFrameQueueEntry entry)
    {
        LinkedListNode<VideoFrameQueueEntry>? node = _entries.First;
        while (node is not null && node.Value.Frame is null)
            node = node.Next;
        if (node is null)
        {
            entry = default;
            return false;
        }

        entry = node.Value;
        _entries.Remove(node);
        _queuedFrames--;
        _queuedBytes = checked(_queuedBytes - entry.Frame!.Length);
        return true;
    }

    private void ReleaseTakenFrameNoLock(YoloVideoFrame frame)
    {
        try
        {
            frame.Dispose();
        }
        finally
        {
            ReleaseOwnershipNoLock(frame.Length);
        }
    }

    private void ReleaseOwnershipNoLock(long bytes)
    {
        if (_ownedFrames <= 0 || _ownedBytes < bytes)
            throw new InvalidOperationException("Video frame ownership is inconsistent.");
        _ownedFrames--;
        _ownedBytes -= bytes;
        Statistics.RemoveOwnership(1, bytes);
    }

    private void ReserveNoLock(long bytes)
    {
        // One producer holds at most one unexchanged read reservation.
        _readReservationBytes = bytes;
        _ownedFrames++;
        _ownedBytes += bytes;
        Statistics.AddOwnership(1, bytes);
    }

    private bool CanReserveReadNoLock(long bytes)
    {
        return _queuedFrames < _maximumQueuedFrames &&
            _ownedFrames < _maximumOwnedFrames &&
            _ownedBytes <= _maximumOwnedBytes - bytes &&
            !(_overflowPolicy == YoloVideoOverflowPolicy.DropOldest &&
                _waitForQueuedFrameRelease &&
                _activeFrames == 0);
    }

    private void PulseReadWaiterNoLock()
    {
        TaskCompletionSource? waiter = _readCapacityWaiter;
        _readCapacityWaiter = null;
        waiter?.TrySetResult();
    }

    private void PulseEntryWaiterNoLock()
    {
        TaskCompletionSource? waiter = _entryWaiter;
        _entryWaiter = null;
        waiter?.TrySetResult();
    }
}

internal readonly record struct VideoFrameQueueEntry(
    YoloVideoFrame? Frame,
    YoloVideoSourceTransition? Transition)
{
    internal bool IsFrame => Frame is not null;
}

internal enum YoloVideoStatistic
{
    FramesRead,
    FramesSelected,
    FramesProcessed,
    FramesDroppedByRate,
    FramesDroppedByQueue,
    FramesDroppedByAge,
    FramesDroppedByReconnect,
    DecodeFailures,
}

internal sealed class YoloVideoStatisticsAccumulator
{
    private long _framesRead;
    private long _framesSelected;
    private long _framesProcessed;
    private long _framesInferred;
    private long? _reconnectStarted;
    private long _lastReconnectTicks = -1;
    private long _framesDroppedByRate;
    private long _framesDroppedByQueue;
    private long _framesDroppedByAge;
    private long _framesDroppedByReconnect;
    private long _decodeFailures;
    private long _reconnectAttempts;
    private long _reconnects;
    private int _currentOwnedFrames;
    private long _currentOwnedBytes;
    private int _peakOwnedFrames;
    private long _peakOwnedBytes;

    internal YoloVideoStatistics Snapshot() => new(
        Volatile.Read(ref _framesRead),
        Volatile.Read(ref _framesSelected),
        Volatile.Read(ref _framesProcessed),
        Volatile.Read(ref _framesDroppedByRate),
        Volatile.Read(ref _framesDroppedByQueue),
        Volatile.Read(ref _framesDroppedByAge),
        Volatile.Read(ref _framesDroppedByReconnect),
        Volatile.Read(ref _decodeFailures),
        Volatile.Read(ref _reconnectAttempts),
        Volatile.Read(ref _reconnects),
        Volatile.Read(ref _currentOwnedFrames),
        Volatile.Read(ref _currentOwnedBytes),
        Volatile.Read(ref _peakOwnedFrames),
        Volatile.Read(ref _peakOwnedBytes))
    {
        FramesInferred = Volatile.Read(ref _framesInferred),
        LastReconnectDuration = RecoveryDuration(),
    };

    private TimeSpan? RecoveryDuration()
    {
        long ticks = Volatile.Read(ref _lastReconnectTicks);
        return ticks < 0 ? null : TimeSpan.FromTicks(ticks);
    }

    internal void InferenceCompleted() => Interlocked.Increment(ref _framesInferred);

    internal void Increment(YoloVideoStatistic statistic)
    {
        switch (statistic)
        {
            case YoloVideoStatistic.FramesRead:
                Interlocked.Increment(ref _framesRead);
                break;
            case YoloVideoStatistic.FramesSelected:
                Interlocked.Increment(ref _framesSelected);
                break;
            case YoloVideoStatistic.FramesProcessed:
                Interlocked.Increment(ref _framesProcessed);
                break;
            case YoloVideoStatistic.FramesDroppedByRate:
                Interlocked.Increment(ref _framesDroppedByRate);
                break;
            case YoloVideoStatistic.FramesDroppedByQueue:
                Interlocked.Increment(ref _framesDroppedByQueue);
                break;
            case YoloVideoStatistic.FramesDroppedByAge:
                Interlocked.Increment(ref _framesDroppedByAge);
                break;
            case YoloVideoStatistic.FramesDroppedByReconnect:
                Interlocked.Increment(ref _framesDroppedByReconnect);
                break;
            case YoloVideoStatistic.DecodeFailures:
                Interlocked.Increment(ref _decodeFailures);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(statistic));
        }
    }

    internal void ReconnectAttempted()
    {
        _reconnectStarted ??= Stopwatch.GetTimestamp();
        Interlocked.Increment(ref _reconnectAttempts);
    }

    internal void Reconnected()
    {
        if (_reconnectStarted is long started)
        {
            Volatile.Write(ref _lastReconnectTicks, Stopwatch.GetElapsedTime(started).Ticks);
            _reconnectStarted = null;
        }
        Interlocked.Increment(ref _reconnects);
    }

    internal void AddDroppedReconnect(int count)
    {
        if (count != 0)
            Interlocked.Add(ref _framesDroppedByReconnect, count);
    }

    internal long DroppedTotal()
    {
        return Volatile.Read(ref _framesDroppedByRate) +
            Volatile.Read(ref _framesDroppedByQueue) +
            Volatile.Read(ref _framesDroppedByAge) +
            Volatile.Read(ref _framesDroppedByReconnect);
    }

    internal void AddOwnership(int frames, long bytes)
    {
        int currentFrames = Interlocked.Add(ref _currentOwnedFrames, frames);
        long currentBytes = Interlocked.Add(ref _currentOwnedBytes, bytes);
        AtomicMax(ref _peakOwnedFrames, currentFrames);
        AtomicMax(ref _peakOwnedBytes, currentBytes);
    }

    internal void ReplaceOwnershipBytes(long previous, long current)
    {
        long currentBytes = Interlocked.Add(ref _currentOwnedBytes, current - previous);
        AtomicMax(ref _peakOwnedBytes, currentBytes);
    }

    internal void RemoveOwnership(int frames, long bytes)
    {
        int currentFrames = Interlocked.Add(ref _currentOwnedFrames, -frames);
        long currentBytes = Interlocked.Add(ref _currentOwnedBytes, -bytes);
        if (currentFrames < 0 || currentBytes < 0)
            throw new InvalidOperationException("Video ownership statistics are inconsistent.");
    }

    internal void AssertNoOwnership()
    {
        if (Volatile.Read(ref _currentOwnedFrames) != 0 ||
            Volatile.Read(ref _currentOwnedBytes) != 0)
            throw new InvalidOperationException(
                "Video ownership statistics are nonzero after teardown.");
    }

    private static void AtomicMax(ref int target, int value)
    {
        int current;
        while (value > (current = Volatile.Read(ref target)) &&
            Interlocked.CompareExchange(ref target, value, current) != current)
        {
        }
    }

    private static void AtomicMax(ref long target, long value)
    {
        long current;
        while (value > (current = Volatile.Read(ref target)) &&
            Interlocked.CompareExchange(ref target, value, current) != current)
        {
        }
    }
}
