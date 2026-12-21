using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.Http;

internal static class YoloVideoRetentionTests
{
    internal static async Task RunAsync(string? modelDirectory)
    {
        if (string.IsNullOrWhiteSpace(modelDirectory))
        {
            VerifyRingRetention();
            return;
        }

        await using YoloVideoLiveTestEnvironment environment =
            await YoloVideoLiveTestEnvironment.CreateAsync(modelDirectory);
        YoloVideoLiveCoordinator coordinator = environment.Coordinator;

        YoloVideoLiveStartResult firstStart = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker firstWorker = await environment.Runner.NextWorkerAsync();
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            firstStart.Job!.JobId,
            YoloVideoJobState.Starting);

        YoloVideoSseAdmission admission = coordinator.OpenSseSubscription(
            firstStart.Job.JobId,
            hasCursor: false,
            cursorValues: []);
        var partialStream = new YoloVideoBlockingWriteStream();
        var response = new DefaultHttpContext();
        response.Response.Body = partialStream;
        Task partialWrite = YoloVideoSseWriter.WriteAsync(
            admission.Subscription!,
            response.Response,
            coordinator,
            CancellationToken.None);
        await partialStream.Started.WaitAsync(TimeSpan.FromSeconds(5));
        firstWorker.Fail(new InvalidOperationException("terminal-1"));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            firstStart.Job.JobId,
            YoloVideoJobState.Failed);
        string? oldestRetainedAfterFirst = coordinator.ListJobs().Jobs[0].JobId;

        string? secondId = null;
        for (int index = 2; index <= 1_001; index++)
        {
            YoloVideoLiveStartResult start = await coordinator.StartJobAsync(
                new YoloVideoStreamStartRequest("camera-1"),
                CancellationToken.None);
            Check(start.Status == YoloVideoLiveStartStatus.Started,
                "terminal record admission " + index);
            YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();
            if (index == 2)
                secondId = start.Job!.JobId;
            worker.Fail(new InvalidOperationException("terminal-" + index));
            await YoloVideoLiveTestEnvironment.WaitForStateAsync(
                coordinator,
                start.Job!.JobId,
                YoloVideoJobState.Failed);
        }

        await partialWrite.WaitAsync(TimeSpan.FromSeconds(10));
        Check(partialStream.BytesWritten > 0, "partial SSE bytes reached the response");
        Check(coordinator.GetJob(firstStart.Job.JobId) is null, "oldest terminal eviction");
        Check(coordinator.OpenSseSubscription(
                firstStart.Job.JobId,
                hasCursor: true,
                cursorValues: ["0"]).Status == YoloVideoSseAdmissionStatus.NotFound,
            "evicted job cannot be replayed");
        Check(coordinator.SubscriberCount == 0, "eviction releases subscriber counters");
        YoloVideoStreamJob[] retained = coordinator.ListJobs().Jobs;
        Check(retained.Length == 1_000 && retained[0].JobId == secondId &&
            oldestRetainedAfterFirst == firstStart.Job.JobId,
            "terminal capacity retention order");
        Check(coordinator.ActiveJobCount == 0, "terminal records release active capacity");

        YoloVideoLiveStartResult replacement = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        Check(replacement.Status == YoloVideoLiveStartStatus.Started,
            "terminal records release model lease");
        YoloVideoScriptedWorker replacementWorker = await environment.Runner.NextWorkerAsync();
        replacementWorker.Fail(new InvalidOperationException("replacement"));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            replacement.Job!.JobId,
            YoloVideoJobState.Failed);
    }

    private static void VerifyRingRetention()
    {
        var writer = new YoloVideoSseWriter();
        for (int index = 1; index <= 1_001; index++)
        {
            writer.Append(
                "state",
                new YoloVideoSseStateData(
                    YoloVideoJobState.Running,
                    index,
                    0,
                    YoloVideoReconnectReason.None,
                    null),
                WebJson.Default.YoloVideoSseStateData);
        }
        Check(writer.LatestEventId == 1_001, "ring event ID");
        Check(writer.OldestEventId == 746, "ring event count");
        Check(writer.IsReplayCursorCurrent(745), "ring boundary cursor");
        Check(!writer.IsReplayCursorCurrent(744), "ring stale cursor");
        Check(writer.ReplayAfter(745).Length == YoloVideoSseWriter.MaximumEvents,
            "ring replay count");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Terminal retention failed: " + message + ".");
    }
}

internal sealed class YoloVideoBlockingWriteStream : Stream
{
    private readonly MemoryStream _written = new();
    private readonly TaskCompletionSource _started =
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    internal Task Started => _started.Task;
    internal long BytesWritten => _written.Length;
    public override bool CanRead => false;
    public override bool CanSeek => false;
    public override bool CanWrite => true;
    public override long Length => throw new NotSupportedException();
    public override long Position
    {
        get => throw new NotSupportedException();
        set => throw new NotSupportedException();
    }

    public override async ValueTask WriteAsync(
        ReadOnlyMemory<byte> buffer,
        CancellationToken cancellationToken = default)
    {
        int length = Math.Max(1, buffer.Length / 2);
        await _written.WriteAsync(buffer[..length], CancellationToken.None);
        _started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
    }

    public override void Flush()
    {
    }

    public override Task FlushAsync(CancellationToken cancellationToken) =>
        Task.CompletedTask;

    public override int Read(byte[] buffer, int offset, int count) =>
        throw new NotSupportedException();

    public override long Seek(long offset, SeekOrigin origin) =>
        throw new NotSupportedException();

    public override void SetLength(long value) => throw new NotSupportedException();

    public override void Write(byte[] buffer, int offset, int count) =>
        throw new NotSupportedException();
}
