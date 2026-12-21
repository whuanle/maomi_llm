using System.Net;
using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

internal static class YoloVideoSseReplayTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        await using YoloVideoLiveTestEnvironment environment =
            await YoloVideoLiveTestEnvironment.CreateAsync(modelDirectory);
        YoloVideoLiveCoordinator coordinator = environment.Coordinator;

        YoloVideoStreamJob first = await environment.StartAsync(HttpStatusCode.Accepted);
        YoloVideoScriptedWorker firstWorker = await environment.Runner.NextWorkerAsync();
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            first.JobId,
            YoloVideoJobState.Starting);

        YoloVideoSseAdmission cutoff = coordinator.OpenSseSubscription(
            first.JobId,
            hasCursor: true,
            cursorValues: ["0"]);
        Check(cutoff.Status == YoloVideoSseAdmissionStatus.Admitted &&
            cutoff.Subscription is not null,
            "cutoff admission");

        firstWorker.PublishTransition(new YoloVideoSourceTransition(
            YoloVideoReadKind.Connected,
            1,
            0,
            YoloVideoReconnectReason.None,
            TimeSpan.Zero));
        firstWorker.PublishFrame(CreateFrame(1, 1));
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            coordinator.GetJob(first.JobId)?.Statistics.FramesProcessed == 1);

        var response = new DefaultHttpContext();
        await using var body = new MemoryStream();
        response.Response.Body = body;
        Task replay = YoloVideoSseWriter.WriteAsync(
            cutoff.Subscription!,
            response.Response,
            coordinator,
            CancellationToken.None);
        firstWorker.Fail(new YoloVideoSourceException(
            YoloVideoSourceError.AuthenticationError,
            isRetryable: false));
        await replay.WaitAsync(TimeSpan.FromSeconds(10));
        string firstWire = Encoding.UTF8.GetString(body.ToArray());
        long[] firstIds = ParseEventIds(firstWire);
        Check(firstIds.SequenceEqual(Enumerable.Range(1, firstIds.Length).Select(i => (long)i)),
            "cutoff handoff IDs are contiguous");
        Check(!firstWire.Contains("event: complete", StringComparison.Ordinal),
            "terminal event kind");
        Check(firstWire.Contains("event: error\ndata:", StringComparison.Ordinal),
            "terminal error event");

        YoloVideoSseAdmission replayAgain = coordinator.OpenSseSubscription(
            first.JobId,
            hasCursor: true,
            cursorValues: ["0"]);
        Check(replayAgain.Status == YoloVideoSseAdmissionStatus.Admitted,
            "retained terminal replay");
        byte[] replayBytes = replayAgain.Subscription!.InitialBytes
            .SelectMany(bytes => bytes)
            .ToArray();
        Check(body.ToArray().SequenceEqual(replayBytes), "original terminal replay bytes");
        Check(!Encoding.UTF8.GetString(replayBytes).Contains("rtsp://", StringComparison.Ordinal),
            "SSE redacts URI");
        coordinator.ReleaseSseSubscription(replayAgain.Subscription!);

        YoloVideoSseAdmission noCursor = coordinator.OpenSseSubscription(
            first.JobId,
            hasCursor: false,
            cursorValues: []);
        Check(noCursor.Status == YoloVideoSseAdmissionStatus.Admitted,
            "terminal snapshot admission");
        string terminalSnapshot = Encoding.UTF8.GetString(noCursor.Subscription!.InitialBytes[0]);
        Check(!terminalSnapshot.Contains("id:", StringComparison.Ordinal) &&
            terminalSnapshot.StartsWith("event: error\n", StringComparison.Ordinal),
            "unnumbered terminal error snapshot");
        coordinator.ReleaseSseSubscription(noCursor.Subscription!);

        using HttpRequestMessage malformed = new(
            HttpMethod.Get,
            $"/v1/vision/streams/{first.JobId}/events");
        malformed.Headers.TryAddWithoutValidation("Last-Event-ID", "+1");
        using HttpResponseMessage malformedResponse = await environment.Client.SendAsync(malformed);
        Check(malformedResponse.StatusCode == HttpStatusCode.BadRequest,
            "malformed cursor status");

        using HttpRequestMessage future = new(
            HttpMethod.Get,
            $"/v1/vision/streams/{first.JobId}/events");
        future.Headers.TryAddWithoutValidation("Last-Event-ID", long.MaxValue.ToString());
        using HttpResponseMessage futureResponse = await environment.Client.SendAsync(future);
        Check(futureResponse.StatusCode == HttpStatusCode.Gone,
            "future cursor status");

        YoloVideoStreamJob active = await environment.StartAsync(HttpStatusCode.Accepted);
        YoloVideoScriptedWorker activeWorker = await environment.Runner.NextWorkerAsync();
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            active.JobId,
            YoloVideoJobState.Starting);
        YoloVideoSseAdmission current = coordinator.OpenSseSubscription(
            active.JobId,
            hasCursor: false,
            cursorValues: []);
        Check(current.Status == YoloVideoSseAdmissionStatus.Admitted &&
            current.Subscription!.InitialBytes.Length == 1 &&
            !Encoding.UTF8.GetString(current.Subscription.InitialBytes[0])
                .StartsWith("id:", StringComparison.Ordinal),
            "unnumbered active state snapshot");
        coordinator.ReleaseSseSubscription(current.Subscription!);

        for (long sequence = 1; sequence <= 270; sequence++)
            activeWorker.PublishFrame(CreateFrame(sequence, 1));
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            coordinator.GetJob(active.JobId)?.Statistics.FramesProcessed == 270);
        Check(coordinator.OpenSseSubscription(
                active.JobId,
                hasCursor: true,
                cursorValues: ["0"]).Status == YoloVideoSseAdmissionStatus.Gone,
            "stale ring cursor");

        long oldest = 272 - YoloVideoSseWriter.MaximumEvents + 1;
        var held = new List<YoloVideoSseSubscription>();
        for (int index = 0; index < 8; index++)
        {
            YoloVideoSseAdmission admission = coordinator.OpenSseSubscription(
                active.JobId,
                hasCursor: true,
                cursorValues: [(oldest - 1).ToString()]);
            Check(admission.Status == YoloVideoSseAdmissionStatus.Admitted,
                "subscriber slot " + index);
            held.Add(admission.Subscription!);
        }
        Check(coordinator.OpenSseSubscription(
                active.JobId,
                hasCursor: true,
                cursorValues: [(oldest - 1).ToString()]).Status ==
            YoloVideoSseAdmissionStatus.CapacityExceeded,
            "per-job subscriber capacity");
        foreach (YoloVideoSseSubscription subscription in held)
            coordinator.ReleaseSseSubscription(subscription);
        Check(coordinator.SubscriberCount == 0, "subscriber release counters");

        activeWorker.Fail(new InvalidOperationException("terminal"));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            active.JobId,
            YoloVideoJobState.Failed);
    }

    internal static YoloVideoEvent CreateFrame(long sequence, long epoch)
    {
        var geometry = new YoloVideoGeometry(16, 16, 16, 16, 16, 16, 48, 0, 1, 1);
        var info = new YoloVideoFrameInfo(sequence, epoch, null, 0, geometry);
        var frame = new YoloVideoFrameResult(
            info,
            [new YoloBox(1, 2, 3, 4, 5, "person", 0.9f)],
            TimeSpan.Zero,
            TimeSpan.Zero,
            TimeSpan.Zero,
            0);
        return YoloVideoEvent.FromFrame(frame);
    }

    private static long[] ParseEventIds(string wire)
    {
        var ids = new List<long>();
        foreach (string block in wire.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
        {
            string[] lines = block.Split('\n');
            if (lines.Length == 0 || !lines[0].StartsWith("id: ", StringComparison.Ordinal))
                throw new InvalidOperationException("SSE event omitted its numeric ID.");
            ids.Add(long.Parse(lines[0][4..]));
        }
        return [.. ids];
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("SSE replay failed: " + message + ".");
    }
}

internal sealed class YoloVideoLiveTestEnvironment : IAsyncDisposable
{
    private readonly string _root;

    private YoloVideoLiveTestEnvironment(
        string root,
        WebVideoTestHost host,
        YoloVideoScriptedRunner runner)
    {
        _root = root;
        Host = host;
        Runner = runner;
        Coordinator = host.Services.GetRequiredService<YoloVideoLiveCoordinator>();
        Client = host.CreateClient();
        AdminClient = host.CreateAdminClient();
    }

    internal WebVideoTestHost Host { get; }
    internal YoloVideoScriptedRunner Runner { get; }
    internal YoloVideoLiveCoordinator Coordinator { get; }
    internal HttpClient Client { get; }
    internal HttpClient AdminClient { get; }
    internal IServiceProvider Services => Host.Services;

    internal static async Task<YoloVideoLiveTestEnvironment> CreateAsync(
        string modelDirectory,
        bool ignoreCancellation = false)
    {
        string root = Path.Combine(
            Path.GetTempPath(),
            "maomi-web-video-sse-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string modelRoot = Path.Combine(root, "models");
            CopyDirectory(modelDirectory, Path.Combine(modelRoot, "model-a"));
            string sourcePath = Path.Combine(root, "sources.json");
            File.WriteAllText(sourcePath, """
                {
                  "sources": [
                    {
                      "id": "camera-1",
                      "model": "model-a",
                      "uri": "rtsp://127.0.0.1:8554/live",
                      "targetFps": 5,
                      "maximumFrameAgeMilliseconds": 750,
                      "openTimeoutMilliseconds": 1000,
                      "readTimeoutMilliseconds": 1000,
                      "initialReconnectDelayMilliseconds": 0,
                      "maximumReconnectDelayMilliseconds": 0,
                      "maximumReconnectAttempts": 2,
                      "applyJitter": false
                    }
                  ]
                }
                """);
            var runner = new YoloVideoScriptedRunner(ignoreCancellation);
            WebVideoTestHost host = await WebVideoTestHost.StartAsync(
                modelRoot,
                new Dictionary<string, string?>
                {
                    [YoloVideoSourceConfigurationLoader.EnvironmentName] = sourcePath,
                },
                runner);
            return new YoloVideoLiveTestEnvironment(root, host, runner);
        }
        catch
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
            throw;
        }
    }

    internal async Task<YoloVideoStreamJob> StartAsync(HttpStatusCode expected)
    {
        using JsonContent content = JsonContent.Create(
            new YoloVideoStreamStartRequest("camera-1"),
            WebJson.Default.YoloVideoStreamStartRequest);
        using HttpResponseMessage response = await AdminClient.PostAsync(
            "/admin/vision/streams",
            content);
        if (response.StatusCode != expected)
            throw new InvalidOperationException($"Expected {expected}, got {response.StatusCode}.");
        return JsonSerializer.Deserialize(
                await response.Content.ReadAsStringAsync(),
                WebJson.Default.YoloVideoStreamJob) ??
            throw new InvalidOperationException("The start response has no job.");
    }

    internal static async Task WaitForStateAsync(
        YoloVideoLiveCoordinator coordinator,
        string jobId,
        YoloVideoJobState state)
    {
        await WaitAsync(() => coordinator.GetJob(jobId)?.State == state);
    }

    internal static async Task WaitAsync(Func<bool> predicate)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(10);
        while (!predicate())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Timed out waiting for live video test state.");
            await Task.Delay(5);
        }
    }

    internal static void CopyDirectory(string source, string destination)
    {
        Directory.CreateDirectory(destination);
        foreach (string file in Directory.GetFiles(source))
            File.Copy(file, Path.Combine(destination, Path.GetFileName(file)), overwrite: true);
        foreach (string directory in Directory.GetDirectories(source))
            CopyDirectory(directory, Path.Combine(destination, Path.GetFileName(directory)));
    }

    public async ValueTask DisposeAsync()
    {
        Client.Dispose();
        AdminClient.Dispose();
        await Host.DisposeAsync();
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }
}

internal sealed class YoloVideoScriptedRunner(bool ignoreCancellation = false)
    : IYoloVideoLiveRunner
{
    private readonly Channel<YoloVideoScriptedWorker> _workers =
        Channel.CreateUnbounded<YoloVideoScriptedWorker>();

    public async IAsyncEnumerable<YoloVideoEvent> RunAsync(
        YoloModel model,
        YoloVideoSourceConfiguration source,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var worker = new YoloVideoScriptedWorker(source.Id, cancellationToken);
        await _workers.Writer.WriteAsync(worker);
        try
        {
            await foreach (YoloVideoEvent item in worker.ReadAsync(
                ignoreCancellation ? CancellationToken.None : cancellationToken))
                yield return item;
        }
        finally
        {
            worker.MarkDisposed();
        }
    }

    internal async Task<YoloVideoScriptedWorker> NextWorkerAsync() =>
        await _workers.Reader.ReadAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10));
}

internal sealed class YoloVideoScriptedWorker(
    string sourceId,
    CancellationToken cancellationToken)
{
    private readonly Channel<YoloVideoEvent> _events =
        Channel.CreateUnbounded<YoloVideoEvent>();
    private readonly TaskCompletionSource _disposed =
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    internal string SourceId { get; } = sourceId;
    internal CancellationToken CancellationToken { get; } = cancellationToken;
    internal Task Disposed => _disposed.Task;

    internal IAsyncEnumerable<YoloVideoEvent> ReadAsync(CancellationToken token) =>
        _events.Reader.ReadAllAsync(token);

    internal void PublishFrame(YoloVideoEvent frame) => _events.Writer.TryWrite(frame);

    internal void PublishTransition(YoloVideoSourceTransition transition) =>
        _events.Writer.TryWrite(YoloVideoEvent.FromTransition(transition));

    internal void Complete() => _events.Writer.TryComplete();

    internal void Fail(Exception error) => _events.Writer.TryComplete(error);

    internal void MarkDisposed() => _disposed.TrySetResult();
}
