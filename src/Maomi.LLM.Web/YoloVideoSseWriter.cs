using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using System.Threading.Channels;

namespace Maomi.LLM.Web;

internal enum YoloVideoSseAdmissionStatus
{
    Admitted,
    InvalidCursor,
    NotFound,
    Gone,
    CapacityExceeded,
    Unavailable,
}

internal readonly record struct YoloVideoSseAdmission(
    YoloVideoSseAdmissionStatus Status,
    YoloVideoSseSubscription? Subscription);

internal readonly record struct YoloVideoSseWireEvent(
    long Id,
    byte[] Bytes);

internal sealed class YoloVideoSseSubscription : IDisposable
{
    private readonly Channel<YoloVideoSseWireEvent> _events =
        Channel.CreateBounded<YoloVideoSseWireEvent>(new BoundedChannelOptions(256)
        {
            SingleReader = true,
            SingleWriter = false,
            AllowSynchronousContinuations = false,
            FullMode = BoundedChannelFullMode.Wait,
        });
    private readonly CancellationTokenSource _abort = new();
    private int _disposed;

    internal YoloVideoSseSubscription(
        string jobId,
        byte[][] initialBytes,
        bool terminal)
    {
        JobId = jobId;
        InitialBytes = initialBytes;
        TerminalAtAdmission = terminal;
        if (terminal)
            _events.Writer.TryComplete();
    }

    internal string JobId { get; }
    internal byte[][] InitialBytes { get; }
    internal bool TerminalAtAdmission { get; }
    internal CancellationToken AbortToken => _abort.Token;
    internal ChannelReader<YoloVideoSseWireEvent> Reader => _events.Reader;
    internal bool CapacityReleased { get; set; }
    internal bool IsAborted { get; private set; }
    internal bool IsLive { get; private set; }

    internal bool TryPublish(YoloVideoSseWireEvent wireEvent)
    {
        if (IsAborted || TerminalAtAdmission || _events.Writer.TryWrite(wireEvent))
            return true;
        Abort();
        return false;
    }

    internal void Complete() => _events.Writer.TryComplete();

    internal YoloVideoSseWireEvent[] BeginLive()
    {
        if (IsAborted)
            return [];
        var pending = new List<YoloVideoSseWireEvent>();
        while (_events.Reader.TryRead(out YoloVideoSseWireEvent wireEvent))
            pending.Add(wireEvent);
        IsLive = true;
        return [.. pending];
    }

    internal void Abort()
    {
        if (IsAborted)
            return;
        IsAborted = true;
        _events.Writer.TryComplete();
        if (!_abort.IsCancellationRequested)
            _abort.Cancel();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _events.Writer.TryComplete();
        _abort.Dispose();
    }
}

internal sealed class YoloVideoSseWriter
{
    internal const int MaximumEvents = 256;
    private static readonly byte[] Keepalive = ": keepalive\n\n"u8.ToArray();
    private readonly Queue<YoloVideoSseWireEvent> _events = new(MaximumEvents);

    internal long LatestEventId { get; private set; }
    internal long? OldestEventId => _events.TryPeek(out YoloVideoSseWireEvent wireEvent)
        ? wireEvent.Id
        : null;
    internal byte[]? TerminalSnapshot { get; private set; }

    internal YoloVideoSseWireEvent Append<T>(
        string eventName,
        T value,
        JsonTypeInfo<T> typeInfo,
        bool terminal = false)
    {
        long eventId = checked(LatestEventId + 1);
        byte[] data = JsonSerializer.SerializeToUtf8Bytes(value, typeInfo);
        byte[] bytes = Encode(eventName, data, eventId);
        var wireEvent = new YoloVideoSseWireEvent(eventId, bytes);
        LatestEventId = eventId;
        _events.Enqueue(wireEvent);
        while (_events.Count > MaximumEvents)
            _events.Dequeue();
        if (terminal)
            TerminalSnapshot = Encode(eventName, data, eventId: null);
        return wireEvent;
    }

    internal byte[][] ReplayAfter(long cursor)
    {
        if (cursor == LatestEventId)
            return [];
        return [.. _events
            .Where(item => item.Id > cursor)
            .Select(item => item.Bytes)];
    }

    internal bool IsReplayCursorCurrent(long cursor)
    {
        if (cursor > LatestEventId)
            return false;
        return OldestEventId is not long oldest || cursor >= oldest - 1;
    }

    internal static byte[] Snapshot<T>(
        string eventName,
        T value,
        JsonTypeInfo<T> typeInfo) =>
        Encode(eventName, JsonSerializer.SerializeToUtf8Bytes(value, typeInfo), eventId: null);

    internal static async Task WriteAsync(
        YoloVideoSseSubscription subscription,
        HttpResponse response,
        YoloVideoLiveCoordinator coordinator,
        CancellationToken cancellationToken)
    {
        using CancellationTokenSource linked = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken,
            subscription.AbortToken);
        CancellationToken token = linked.Token;
        try
        {
            foreach (byte[] bytes in subscription.InitialBytes)
                await WriteAndFlushAsync(response, bytes, token).ConfigureAwait(false);

            if (subscription.TerminalAtAdmission)
                return;

            YoloVideoSseWireEvent[] handoff = coordinator.BeginSseHandoff(subscription);
            foreach (YoloVideoSseWireEvent wireEvent in handoff)
                await WriteAndFlushAsync(response, wireEvent.Bytes, token).ConfigureAwait(false);

            while (true)
            {
                using var waitCancellation = CancellationTokenSource.CreateLinkedTokenSource(token);
                Task<bool> wait = subscription.Reader
                    .WaitToReadAsync(waitCancellation.Token)
                    .AsTask();
                bool available;
                try
                {
                    available = await wait.WaitAsync(
                        coordinator.SseKeepaliveInterval,
                        coordinator.TimeProvider,
                        token).ConfigureAwait(false);
                }
                catch (TimeoutException)
                {
                    waitCancellation.Cancel();
                    try
                    {
                        await wait.ConfigureAwait(false);
                    }
                    catch (OperationCanceledException) when (waitCancellation.IsCancellationRequested)
                    {
                    }
                    await WriteAndFlushAsync(response, Keepalive, token).ConfigureAwait(false);
                    continue;
                }

                if (!available)
                    return;
                while (subscription.Reader.TryRead(out YoloVideoSseWireEvent wireEvent))
                    await WriteAndFlushAsync(response, wireEvent.Bytes, token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
        }
        catch (IOException) when (cancellationToken.IsCancellationRequested ||
            subscription.IsAborted)
        {
        }
        finally
        {
            coordinator.ReleaseSseSubscription(subscription);
        }
    }

    private static byte[] Encode(string eventName, byte[] data, long? eventId)
    {
        string prefix = eventId is long id
            ? string.Concat("id: ", id.ToString(CultureInfo.InvariantCulture), "\nevent: ", eventName, "\ndata: ")
            : string.Concat("event: ", eventName, "\ndata: ");
        byte[] prefixBytes = Encoding.UTF8.GetBytes(prefix);
        byte[] bytes = new byte[checked(prefixBytes.Length + data.Length + 2)];
        prefixBytes.CopyTo(bytes, 0);
        data.CopyTo(bytes, prefixBytes.Length);
        bytes[^2] = (byte)'\n';
        bytes[^1] = (byte)'\n';
        return bytes;
    }

    private static async Task WriteAndFlushAsync(
        HttpResponse response,
        byte[] bytes,
        CancellationToken cancellationToken)
    {
        await response.Body.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
        await response.Body.FlushAsync(cancellationToken).ConfigureAwait(false);
    }
}
