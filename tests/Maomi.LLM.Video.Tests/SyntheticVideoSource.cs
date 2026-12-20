using System.Buffers;
using Maomi.LLM.Runtime.Models.Vision.Video;

internal sealed class SyntheticVideoSource : IYoloVideoSource
{
    private readonly Queue<SyntheticVideoRead> _reads;
    private readonly SyntheticOwnerTracker _owners = new();
    private int _activeReads;
    private int _readCount;
    private int _disposeCount;

    private SyntheticVideoSource(
        YoloVideoGeometry geometry,
        long maximumFrameBytes,
        IEnumerable<SyntheticVideoRead> reads)
    {
        Geometry = geometry;
        Info = new YoloVideoSourceInfo(
            geometry,
            maximumFrameBytes,
            NominalFramesPerSecond: null,
            Duration: null);
        _reads = new Queue<SyntheticVideoRead>(reads);
    }

    internal YoloVideoGeometry Geometry { get; }
    internal YoloVideoSourceInfo Info { get; }
    internal int ReadCount => Volatile.Read(ref _readCount);
    internal int DisposeCount => Volatile.Read(ref _disposeCount);
    internal int OutstandingOwners => _owners.Outstanding;
    internal int PeakOutstandingOwners => _owners.Peak;
    internal int OwnerDisposals => _owners.Disposals;
    internal bool IsDisposed => DisposeCount != 0;

    YoloVideoSourceInfo IYoloVideoSource.Info => Info;

    internal static SyntheticVideoSource Script(
        IEnumerable<SyntheticVideoRead> reads,
        YoloVideoGeometry? geometry = null,
        long? maximumFrameBytes = null)
    {
        YoloVideoGeometry actualGeometry = geometry ?? DefaultGeometry;
        return new SyntheticVideoSource(
            actualGeometry,
            maximumFrameBytes ?? actualGeometry.PixelExtentBytes,
            reads);
    }

    internal static SyntheticVideoSource Frames(
        int count,
        Func<int, YoloVideoFrameInfo>? frameInfo = null,
        int maximumQueuedFrames = 1,
        long? maximumFrameBytes = null)
    {
        _ = maximumQueuedFrames;
        var reads = Enumerable.Range(1, count)
            .Select(sequence => frameInfo is null
                ? Frame(sequence)
                : Frame(sequence, frameInfo(sequence)))
            .Append(EndOfStream());
        return Script(reads.Prepend(Connected()),
            maximumFrameBytes: maximumFrameBytes);
    }

    internal static SyntheticVideoRead Frame(
        long sequenceNumber,
        long epoch = 0,
        long arrivalTicks = 0,
        YoloVideoTimestamp? timestamp = null,
        YoloVideoGeometry? geometry = null,
        int? exposedLengthAfterCreation = null,
        bool throwOnDispose = false)
    {
        return new SyntheticVideoRead((source, _) =>
        {
            YoloVideoGeometry frameGeometry = geometry ?? source.Geometry;
            var info = new YoloVideoFrameInfo(
                sequenceNumber,
                epoch,
                timestamp,
                arrivalTicks,
                frameGeometry);
            var owner = source._owners.Create(
                checked((int)frameGeometry.PixelExtentBytes),
                throwOnDispose);
            YoloVideoFrame frame = YoloVideoFrame.CreateOwned(
                info,
                owner,
                checked((int)frameGeometry.PixelExtentBytes));
            if (exposedLengthAfterCreation is int length)
                owner.ExposedLength = length;
            return ValueTask.FromResult<YoloVideoReadResult?>(
                YoloVideoReadResult.FromFrame(frame));
        });
    }

    internal static SyntheticVideoRead Frame(
        long sequenceNumber,
        YoloVideoFrameInfo frameInfo,
        int? exposedLengthAfterCreation = null,
        bool throwOnDispose = false)
    {
        return new SyntheticVideoRead((source, _) =>
        {
            var owner = source._owners.Create(
                checked((int)frameInfo.Geometry.PixelExtentBytes),
                throwOnDispose);
            YoloVideoFrame frame = YoloVideoFrame.CreateOwned(
                frameInfo,
                owner,
                checked((int)frameInfo.Geometry.PixelExtentBytes));
            if (exposedLengthAfterCreation is int length)
                owner.ExposedLength = length;
            return ValueTask.FromResult<YoloVideoReadResult?>(
                YoloVideoReadResult.FromFrame(frame));
        });
    }

    internal static SyntheticVideoRead Connected(long epoch = 0) => Transition(
        YoloVideoReadKind.Connected,
        epoch,
        attempt: 0,
        YoloVideoReconnectReason.None,
        TimeSpan.Zero);

    internal static SyntheticVideoRead Reconnecting(
        long epoch,
        int attempt,
        YoloVideoReconnectReason reason,
        int delayMilliseconds) => Transition(
            YoloVideoReadKind.Reconnecting,
            epoch,
            attempt,
            reason,
            TimeSpan.FromMilliseconds(delayMilliseconds));

    internal static SyntheticVideoRead Reconnected(long epoch, int attempt) => Transition(
        YoloVideoReadKind.Reconnected,
        epoch,
        attempt,
        YoloVideoReconnectReason.None,
        TimeSpan.Zero);

    internal static SyntheticVideoRead Transition(
        YoloVideoReadKind kind,
        long epoch,
        int attempt,
        YoloVideoReconnectReason reason,
        TimeSpan retryDelay) => new((_, _) =>
            ValueTask.FromResult<YoloVideoReadResult?>(
                YoloVideoReadResult.FromTransition(new YoloVideoSourceTransition(
                    kind,
                    epoch,
                    attempt,
                    reason,
                    retryDelay))));

    internal static SyntheticVideoRead NullResult() =>
        new((_, _) => ValueTask.FromResult<YoloVideoReadResult?>(null));

    internal static SyntheticVideoRead EndOfStream() =>
        new((_, _) => ValueTask.FromResult<YoloVideoReadResult?>(
            YoloVideoReadResult.EndOfStream));

    internal static SyntheticVideoRead Fault(Exception error) =>
        new((_, _) => ValueTask.FromException<YoloVideoReadResult?>(error));

    internal static SyntheticVideoRead Block(SyntheticReadGate gate) =>
        new((_, cancellationToken) => gate.ReadAsync(cancellationToken));

    internal static SyntheticVideoRead Gate(
        SyntheticReadGate gate,
        SyntheticVideoRead read) =>
        new(async (source, cancellationToken) =>
        {
            await gate.WaitAsync(cancellationToken);
            return await read.ReadAsync(source, cancellationToken);
        });

    internal static SyntheticVideoRead BlockWithThrowingCancellationCallback(
        SyntheticReadGate gate,
        Exception error) => new(async (_, cancellationToken) =>
        {
            ValueTask<YoloVideoReadResult?> pending =
                gate.ReadAsync(cancellationToken);
            using CancellationTokenRegistration registration =
                cancellationToken.Register(() => throw error);
            return await pending;
        });

    public async ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        if (Interlocked.CompareExchange(ref _activeReads, 1, 0) != 0)
            throw new InvalidOperationException("Synthetic source already has an active read.");
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            Interlocked.Increment(ref _readCount);
            SyntheticVideoRead read;
            lock (_reads)
            {
                if (_reads.Count == 0)
                    throw new InvalidOperationException("Synthetic read script exhausted.");
                read = _reads.Dequeue();
            }

            YoloVideoReadResult? result = await read.ReadAsync(this, cancellationToken);
            return result!;
        }
        finally
        {
            Volatile.Write(ref _activeReads, 0);
        }
    }

    public ValueTask DisposeAsync()
    {
        Interlocked.Increment(ref _disposeCount);
        return ValueTask.CompletedTask;
    }

    internal static YoloVideoGeometry DefaultGeometry { get; } =
        new(1, 1, 1, 1, 1, 1, 3, 0, 1, 1);
}

internal sealed class SyntheticVideoRead
{
    private readonly Func<SyntheticVideoSource, CancellationToken,
        ValueTask<YoloVideoReadResult?>> _read;

    internal SyntheticVideoRead(
        Func<SyntheticVideoSource, CancellationToken,
            ValueTask<YoloVideoReadResult?>> read)
    {
        _read = read;
    }

    internal ValueTask<YoloVideoReadResult?> ReadAsync(
        SyntheticVideoSource source,
        CancellationToken cancellationToken) =>
        _read(source, cancellationToken);
}

internal sealed class SyntheticReadGate
{
    private readonly TaskCompletionSource EnteredSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource ReleaseSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _cancellationObservations;

    internal Task Entered => EnteredSource.Task;
    internal int CancellationObservations => Volatile.Read(ref _cancellationObservations);

    internal void Release() => ReleaseSource.TrySetResult();

    internal async ValueTask WaitAsync(CancellationToken cancellationToken)
    {
        EnteredSource.TrySetResult();
        try
        {
            await ReleaseSource.Task.WaitAsync(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            Interlocked.Increment(ref _cancellationObservations);
            throw;
        }
    }

    internal async ValueTask<YoloVideoReadResult?> ReadAsync(
        CancellationToken cancellationToken)
    {
        await WaitAsync(cancellationToken);
        return YoloVideoReadResult.EndOfStream;
    }
}

internal sealed class SyntheticOwnerTracker
{
    private int _outstanding;
    private int _peak;
    private int _disposals;

    internal int Outstanding => Volatile.Read(ref _outstanding);
    internal int Peak => Volatile.Read(ref _peak);
    internal int Disposals => Volatile.Read(ref _disposals);

    internal SyntheticMemoryOwner Create(int length, bool throwOnDispose = false)
    {
        int outstanding = Interlocked.Increment(ref _outstanding);
        AtomicMax(ref _peak, outstanding);
        return new SyntheticMemoryOwner(length, this, throwOnDispose);
    }

    internal void Disposed()
    {
        Interlocked.Decrement(ref _outstanding);
        Interlocked.Increment(ref _disposals);
    }

    private static void AtomicMax(ref int target, int value)
    {
        int current;
        while (value > (current = Volatile.Read(ref target)) &&
            Interlocked.CompareExchange(ref target, value, current) != current)
        {
        }
    }
}

internal sealed class SyntheticMemoryOwner : IMemoryOwner<byte>
{
    private readonly byte[] _bytes;
    private readonly SyntheticOwnerTracker _tracker;
    private readonly bool _throwOnDispose;
    private int _exposedLength;
    private int _disposed;

    internal SyntheticMemoryOwner(
        int length,
        SyntheticOwnerTracker tracker,
        bool throwOnDispose)
    {
        _bytes = new byte[length];
        _tracker = tracker;
        _throwOnDispose = throwOnDispose;
        _exposedLength = length;
    }

    internal int ExposedLength
    {
        get => Volatile.Read(ref _exposedLength);
        set => Volatile.Write(ref _exposedLength, value);
    }

    public Memory<byte> Memory => _bytes.AsMemory(0, ExposedLength);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _tracker.Disposed();
        if (_throwOnDispose)
            throw new SyntheticOwnerDisposeException();
    }
}

internal sealed class SyntheticOwnerDisposeException : Exception;
