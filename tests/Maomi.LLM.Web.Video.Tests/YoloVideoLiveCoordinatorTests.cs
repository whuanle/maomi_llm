using System.Net;
using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Threading.Channels;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Web;
using Microsoft.Extensions.DependencyInjection;

internal static class YoloVideoLiveCoordinatorTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        string root = Path.Combine(
            Path.GetTempPath(),
            "maomi-web-video-live-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string modelRoot = Path.Combine(root, "models");
            CopyDirectory(modelDirectory, Path.Combine(modelRoot, "model-a"));
            CopyDirectory(modelDirectory, Path.Combine(modelRoot, "model-b"));
            string sources = WriteSources(root);
            var runner = new ScriptedRunner();
            await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(
                modelRoot,
                new Dictionary<string, string?>
                {
                    [YoloVideoSourceConfigurationLoader.EnvironmentName] = sources,
                },
                runner);
            YoloVideoLiveCoordinator coordinator = host.Services
                .GetRequiredService<YoloVideoLiveCoordinator>();
            using HttpClient client = host.CreateAdminClient();

            YoloVideoStreamJob first = await StartAsync(client, "camera-1", HttpStatusCode.Accepted);
            Check(first.State == YoloVideoJobState.Queued, "initial state is queued");
            ScriptedWorker firstWorker = await runner.GetWorkerAsync("camera-1");
            await WaitForStateAsync(coordinator, first.JobId, YoloVideoJobState.Starting);

            firstWorker.PublishTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Connected,
                1,
                0,
                YoloVideoReconnectReason.None,
                TimeSpan.Zero));
            await WaitForStateAsync(coordinator, first.JobId, YoloVideoJobState.Running);
            firstWorker.PublishTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Reconnecting,
                1,
                1,
                YoloVideoReconnectReason.ReadTimeout,
                TimeSpan.FromMilliseconds(25)));
            await WaitForStateAsync(coordinator, first.JobId, YoloVideoJobState.Reconnecting);
            firstWorker.PublishTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Reconnected,
                2,
                1,
                YoloVideoReconnectReason.None,
                TimeSpan.Zero));
            await WaitForStateAsync(coordinator, first.JobId, YoloVideoJobState.Running);
            firstWorker.PublishFrame(CreateFrame(1, 2));
            await WaitAsync(() => coordinator.GetJob(first.JobId)?.Statistics.FramesProcessed == 1);

            YoloVideoStreamJob second = await StartAsync(client, "camera-2", HttpStatusCode.Accepted);
            ScriptedWorker secondWorker = await runner.GetWorkerAsync("camera-2");
            Check(coordinator.ActiveJobCount == 2, "two active jobs admitted");
            using JsonContent fullContent = JsonContent.Create(
                new YoloVideoStreamStartRequest("camera-3"),
                WebJson.Default.YoloVideoStreamStartRequest);
            using HttpResponseMessage full = await client.PostAsync(
                "/admin/vision/streams",
                fullContent);
            Check(full.StatusCode == HttpStatusCode.TooManyRequests, "third active job rejected");

            string listJson = await client.GetStringAsync("/admin/vision/streams");
            Check(!listJson.Contains("rtsp://", StringComparison.Ordinal) &&
                !listJson.Contains("127.0.0.1", StringComparison.Ordinal), "list redacts source URI");
            YoloVideoStreamListResponse list = JsonSerializer.Deserialize(
                listJson,
                WebJson.Default.YoloVideoStreamListResponse)!;
            Check(list.Jobs.Length == 2 && list.Jobs.All(job => job.Error is null), "no ghost job");

            firstWorker.Fail(new YoloVideoSourceException(
                YoloVideoSourceError.AuthenticationError,
                isRetryable: false));
            await WaitForStateAsync(coordinator, first.JobId, YoloVideoJobState.Failed);
            await firstWorker.Disposed.WaitAsync(TimeSpan.FromSeconds(5));
            YoloVideoStreamJob failed = coordinator.GetJob(first.JobId)!;
            Check(failed.TerminalAt is not null && failed.Error?.Code == "AuthenticationError",
                "failure terminal state after cleanup");
            Check(coordinator.ActiveJobCount == 1, "terminal job releases capacity and lease");

            YoloVideoLiveStateObservation[] history = coordinator.GetStateHistory(first.JobId);
            Check(history.Select(item => item.State).Contains(YoloVideoJobState.Queued) &&
                history.Select(item => item.State).Contains(YoloVideoJobState.Starting) &&
                history.Select(item => item.State).Contains(YoloVideoJobState.Reconnecting),
                "state transition history");

            YoloVideoStreamJob replacement = await StartAsync(
                client,
                "camera-3",
                HttpStatusCode.Accepted);
            Check(replacement.State == YoloVideoJobState.Queued,
                "released model lease and job capacity reusable");

            secondWorker.Complete();
            await runner.GetWorkerAsync("camera-3");
            Console.WriteLine("PASS live job admission/state.");
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    private static async Task<YoloVideoStreamJob> StartAsync(
        HttpClient client,
        string sourceId,
        HttpStatusCode expected)
    {
        using JsonContent content = JsonContent.Create(
            new YoloVideoStreamStartRequest(sourceId),
            WebJson.Default.YoloVideoStreamStartRequest);
        using HttpResponseMessage response = await client.PostAsync(
            "/admin/vision/streams",
            content);
        Check(response.StatusCode == expected, "start status for " + sourceId);
        string json = await response.Content.ReadAsStringAsync();
        return JsonSerializer.Deserialize(json, WebJson.Default.YoloVideoStreamJob) ??
            throw new InvalidOperationException("Start response has no job.");
    }

    private static async Task WaitForStateAsync(
        YoloVideoLiveCoordinator coordinator,
        string jobId,
        YoloVideoJobState state)
    {
        await WaitAsync(() => coordinator.GetJob(jobId)?.State == state);
    }

    private static async Task WaitAsync(Func<bool> predicate)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(10);
        while (!predicate())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Timed out waiting for the live coordinator state.");
            await Task.Delay(10);
        }
    }

    private static YoloVideoEvent CreateFrame(long sequence, long epoch)
    {
        var geometry = new YoloVideoGeometry(16, 16, 16, 16, 16, 16, 48, 0, 1, 1);
        var info = new YoloVideoFrameInfo(
            sequence,
            epoch,
            null,
            0,
            geometry);
        var result = new YoloVideoFrameResult(
            info,
            [new YoloBox(1, 2, 3, 4, 5, "person", 0.9f)],
            TimeSpan.Zero,
            TimeSpan.Zero,
            TimeSpan.Zero,
            0);
        return YoloVideoEvent.FromFrame(result);
    }

    private static string WriteSources(string root)
    {
        string path = Path.Combine(root, "sources.json");
        File.WriteAllText(path, """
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
                },
                {
                  "id": "camera-2",
                  "model": "model-b",
                  "uri": "rtsp://127.0.0.1:8555/live",
                  "targetFps": 5,
                  "maximumFrameAgeMilliseconds": 750,
                  "openTimeoutMilliseconds": 1000,
                  "readTimeoutMilliseconds": 1000,
                  "initialReconnectDelayMilliseconds": 0,
                  "maximumReconnectDelayMilliseconds": 0,
                  "maximumReconnectAttempts": 2,
                  "applyJitter": false
                },
                {
                  "id": "camera-3",
                  "model": "model-a",
                  "uri": "rtsp://127.0.0.1:8556/live",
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
        return path;
    }

    private static void CopyDirectory(string source, string destination)
    {
        Directory.CreateDirectory(destination);
        foreach (string file in Directory.GetFiles(source))
            File.Copy(file, Path.Combine(destination, Path.GetFileName(file)), overwrite: true);
        foreach (string directory in Directory.GetDirectories(source))
            CopyDirectory(directory, Path.Combine(destination, Path.GetFileName(directory)));
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Live coordinator failed: " + message + ".");
    }

    private sealed class ScriptedRunner : IYoloVideoLiveRunner
    {
        private readonly Dictionary<string, TaskCompletionSource<ScriptedWorker>> _workers =
            new(StringComparer.Ordinal);
        private readonly object _gate = new();

        public async IAsyncEnumerable<YoloVideoEvent> RunAsync(
            YoloModel model,
            YoloVideoSourceConfiguration source,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var worker = new ScriptedWorker(source.Id);
            TaskCompletionSource<ScriptedWorker> completion;
            lock (_gate)
            {
                if (!_workers.TryGetValue(source.Id, out completion!))
                {
                    completion = new TaskCompletionSource<ScriptedWorker>(
                        TaskCreationOptions.RunContinuationsAsynchronously);
                    _workers.Add(source.Id, completion);
                }
            }
            completion.TrySetResult(worker);
            try
            {
                await foreach (YoloVideoEvent @event in worker.ReadAsync(cancellationToken))
                    yield return @event;
            }
            finally
            {
                worker.MarkDisposed();
            }
        }

        internal async Task<ScriptedWorker> GetWorkerAsync(string sourceId)
        {
            TaskCompletionSource<ScriptedWorker> completion;
            lock (_gate)
            {
                if (!_workers.TryGetValue(sourceId, out completion!))
                {
                    completion = new TaskCompletionSource<ScriptedWorker>(
                        TaskCreationOptions.RunContinuationsAsynchronously);
                    _workers.Add(sourceId, completion);
                }
            }
            return await completion.Task.WaitAsync(TimeSpan.FromSeconds(10));
        }
    }

    private sealed class ScriptedWorker(string sourceId)
    {
        private readonly Channel<YoloVideoEvent> _events = Channel.CreateUnbounded<YoloVideoEvent>(
            new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });
        private readonly TaskCompletionSource _disposed =
            new(TaskCreationOptions.RunContinuationsAsynchronously);

        internal string SourceId { get; } = sourceId;
        internal Task Disposed => _disposed.Task;

        internal IAsyncEnumerable<YoloVideoEvent> ReadAsync(CancellationToken cancellationToken) =>
            _events.Reader.ReadAllAsync(cancellationToken);

        internal void PublishFrame(YoloVideoEvent @event) => _events.Writer.TryWrite(@event);

        internal void PublishTransition(YoloVideoSourceTransition transition) =>
            _events.Writer.TryWrite(YoloVideoEvent.FromTransition(transition));

        internal void Complete() => _events.Writer.TryComplete();

        internal void Fail(Exception error) => _events.Writer.TryComplete(error);

        internal void MarkDisposed() => _disposed.TrySetResult();
    }
}
