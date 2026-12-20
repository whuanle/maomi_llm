using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class VideoOwnershipTests
{
    public static void Run()
    {
        YoloVideoFrameInfo info = Frame();
        var owner = new CountingMemoryOwner(12);
        YoloVideoFrame frame = YoloVideoFrame.CreateOwned(info, owner, 12);
        Check(frame.Length == 12 && frame.Pixels.Length == 12,
            "Owned length is exact.");
        frame.Dispose();
        frame.Dispose();
        Check(owner.Disposals == 1,
            "Double disposal releases the owner once.");
        Check(frame.Pixels.IsEmpty, "Disposed Pixels is empty memory.");
        Check(frame.Info == info, "Metadata remains readable after disposal.");

        var concurrentOwner = new CountingMemoryOwner(12);
        YoloVideoFrame concurrentFrame = YoloVideoFrame.CreateOwned(
            info, concurrentOwner, 12);
        Parallel.For(0, 16, _ => concurrentFrame.Dispose());
        Check(concurrentOwner.Disposals == 1,
            "Concurrent disposal releases the owner exactly once.");

        var invalidOwner = new CountingMemoryOwner(12);
        Expect<ArgumentOutOfRangeException>(() => YoloVideoFrame.CreateOwned(
            Frame(stride: 5), invalidOwner, 10));
        Check(invalidOwner.Disposals == 1,
            "Factory validation failure consumes and releases the owner once.");

        var shortOwner = new CountingMemoryOwner(11);
        Expect<ArgumentException>(() => YoloVideoFrame.CreateOwned(
            info, shortOwner, 12));
        Check(shortOwner.Disposals == 1,
            "A short exposed owner buffer is rejected and released.");

        var oversizedOwner = new CountingMemoryOwner(13);
        Expect<ArgumentException>(() => YoloVideoFrame.CreateOwned(
            info, oversizedOwner, 12));
        Check(oversizedOwner.Disposals == 1,
            "An oversized exposed owner buffer is rejected and released.");

        Expect<ArgumentNullException>(() => YoloVideoFrame.CreateOwned(
            info, null!, 12));

        Check(typeof(YoloVideoFrame).IsSealed,
            "Owned video frames are sealed.");
        Check(typeof(IDisposable).IsAssignableFrom(typeof(YoloVideoFrame)),
            "Owned video frames implement IDisposable.");
        Check(typeof(YoloVideoFrame).GetConstructors().Length == 0,
            "Owned frame construction is factory-only.");

        CheckReadUnions(info);
        CheckEventUnions(frame.Info);
        CheckSourceInterface();

        Console.WriteLine("PASS YOLO video ownership and unions.");
    }

    internal static YoloVideoFrameInfo Frame(
        int stride = 6,
        int rotation = 0,
        int sampleAspectRatioNumerator = 1,
        int sampleAspectRatioDenominator = 1,
        YoloVideoTimestamp? timestamp = null)
    {
        return new YoloVideoFrameInfo(
            1,
            0,
            timestamp,
            123,
            new YoloVideoGeometry(
                2,
                2,
                2,
                2,
                2,
                2,
                stride,
                rotation,
                sampleAspectRatioNumerator,
                sampleAspectRatioDenominator));
    }

    private static void CheckReadUnions(YoloVideoFrameInfo info)
    {
        var owner = new CountingMemoryOwner(12);
        YoloVideoFrame owned = YoloVideoFrame.CreateOwned(info, owner, 12);
        YoloVideoReadResult frameResult = YoloVideoReadResult.FromFrame(owned);
        Check(frameResult.Kind == YoloVideoReadKind.Frame &&
            frameResult.Frame == owned && frameResult.Transition is null,
            "Read frame result has only a frame.");

        foreach (YoloVideoReadKind kind in new[]
        {
            YoloVideoReadKind.Connected,
            YoloVideoReadKind.Reconnecting,
            YoloVideoReadKind.Reconnected,
        })
        {
            var transition = new YoloVideoSourceTransition(
                kind, 2, 3, YoloVideoReconnectReason.NetworkIo,
                TimeSpan.FromMilliseconds(25));
            YoloVideoReadResult result = YoloVideoReadResult.FromTransition(transition);
            Check(result.Kind == kind && result.Frame is null &&
                result.Transition == transition,
                $"Read transition {kind} has only its transition.");
        }

        YoloVideoReadResult eof = YoloVideoReadResult.EndOfStream;
        Check(eof == YoloVideoReadResult.EndOfStream &&
            eof.Kind == YoloVideoReadKind.EndOfStream &&
            eof.Frame is null && eof.Transition is null,
            "End of stream is an immutable singleton shape.");
        Check(IsNull(default(YoloVideoReadResult)),
            "A default read union is null.");

        Expect<ArgumentNullException>(() => YoloVideoReadResult.FromFrame(null!));
        Expect<ArgumentOutOfRangeException>(() =>
            YoloVideoReadResult.FromTransition(Transition(YoloVideoReadKind.Frame)));
        Expect<ArgumentOutOfRangeException>(() =>
            YoloVideoReadResult.FromTransition(Transition(YoloVideoReadKind.EndOfStream)));

        CheckPrivateUnion<YoloVideoReadResult>(
            "Read result is a sealed private-constructor union.");
        owned.Dispose();
    }

    private static void CheckEventUnions(YoloVideoFrameInfo info)
    {
        YoloBox[] boxes = [new YoloBox(1, 2, 3, 4, 5, "target", 0.75f)];
        var frameResult = new YoloVideoFrameResult(
            info,
            boxes,
            TimeSpan.FromMilliseconds(1),
            TimeSpan.FromMilliseconds(2),
            TimeSpan.FromMilliseconds(3),
            4);
        Check(frameResult.Frame == info && ReferenceEquals(frameResult.Boxes, boxes) &&
            frameResult.QueueDelay == TimeSpan.FromMilliseconds(1) &&
            frameResult.ProcessingDuration == TimeSpan.FromMilliseconds(2) &&
            frameResult.DetectDuration == TimeSpan.FromMilliseconds(3) &&
            frameResult.FramesDroppedBefore == 4,
            "Frame result preserves exact metadata and timing fields.");
        string[] resultProperties = typeof(YoloVideoFrameResult)
            .GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Select(property => property.Name)
            .ToArray();
        Check(resultProperties.SequenceEqual([
                "Frame", "Boxes", "QueueDelay", "ProcessingDuration",
                "DetectDuration", "FramesDroppedBefore"]),
            "Frame result has exactly the frozen fields.");
        Check(!resultProperties.Any(name =>
                name.Contains("Pixel", StringComparison.Ordinal) ||
                name.Contains("Image", StringComparison.Ordinal)),
            "Frame result carries no pixels or image.");

        YoloVideoEvent frameEvent = YoloVideoEvent.FromFrame(frameResult);
        Check(frameEvent.Kind == YoloVideoEventKind.Frame &&
            frameEvent.Frame == frameResult && frameEvent.Transition is null,
            "Session frame event has only a frame result.");

        foreach (YoloVideoReadKind kind in new[]
        {
            YoloVideoReadKind.Connected,
            YoloVideoReadKind.Reconnecting,
            YoloVideoReadKind.Reconnected,
        })
        {
            YoloVideoSourceTransition transition = Transition(kind);
            YoloVideoEvent transitionEvent = YoloVideoEvent.FromTransition(transition);
            Check(transitionEvent.Kind == YoloVideoEventKind.Transition &&
                transitionEvent.Frame is null &&
                transitionEvent.Transition == transition,
                $"Session transition {kind} has no frame result.");
        }

        Expect<ArgumentNullException>(() => YoloVideoEvent.FromFrame(null!));
        Expect<ArgumentOutOfRangeException>(() =>
            YoloVideoEvent.FromTransition(Transition(YoloVideoReadKind.Frame)));
        Expect<ArgumentOutOfRangeException>(() =>
            YoloVideoEvent.FromTransition(Transition(YoloVideoReadKind.EndOfStream)));
        Check(IsNull(default(YoloVideoEvent)),
            "A default event union is null.");
        CheckPrivateUnion<YoloVideoEvent>(
            "Session event is a sealed private-constructor union.");
    }

    private static void CheckSourceInterface()
    {
        Type type = typeof(IYoloVideoSource);
        Check(type.IsInterface && typeof(IAsyncDisposable).IsAssignableFrom(type),
            "Video sources implement the exact async-disposable interface.");
        PropertyInfo? info = type.GetProperty("Info");
        MethodInfo? read = type.GetMethod("ReadAsync");
        Check(info?.PropertyType == typeof(YoloVideoSourceInfo) &&
            read?.ReturnType == typeof(ValueTask<YoloVideoReadResult>) &&
            read.GetParameters() is [ParameterInfo { ParameterType: var parameterType }]
            && parameterType == typeof(CancellationToken),
            "Video source metadata and ValueTask read contract are exact.");
    }

    private static void CheckPrivateUnion<
        [DynamicallyAccessedMembers(
            DynamicallyAccessedMemberTypes.PublicConstructors |
            DynamicallyAccessedMemberTypes.NonPublicConstructors)] T>(string message)
        where T : class
    {
        Type type = typeof(T);
        ConstructorInfo[] constructors = type.GetConstructors(
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        Check(type.IsSealed && constructors.Length == 1 && constructors[0].IsPrivate,
            message);
    }

    private static YoloVideoSourceTransition Transition(YoloVideoReadKind kind) =>
        new(kind, 0, 0, YoloVideoReconnectReason.None, TimeSpan.Zero);

    private static bool IsNull<T>(T? value)
        where T : class => value is null;

    private static TException Expect<TException>(Action action)
        where TException : Exception
    {
        try { action(); }
        catch (Exception error)
        {
            if (error.GetType() != typeof(TException))
                throw new InvalidOperationException(
                    $"Expected exact {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return (TException)error;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}

internal sealed class CountingMemoryOwner : IMemoryOwner<byte>
{
    private readonly byte[] _buffer;
    private int _disposals;

    public CountingMemoryOwner(int length)
    {
        _buffer = new byte[length];
    }

    public int Disposals => Volatile.Read(ref _disposals);
    public Memory<byte> Memory => _buffer;
    public void Dispose() => Interlocked.Increment(ref _disposals);
}
