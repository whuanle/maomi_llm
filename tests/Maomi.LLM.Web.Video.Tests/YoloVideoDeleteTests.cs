using System.Net;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Web;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

internal static class YoloVideoDeleteTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        await VerifyCooperativeHttpStopAsync(modelDirectory);
        await VerifyDeadlineAndTriggerLatchingAsync(modelDirectory);
    }

    private static async Task VerifyCooperativeHttpStopAsync(string modelDirectory)
    {
        await using YoloVideoLiveTestEnvironment environment =
            await YoloVideoLiveTestEnvironment.CreateAsync(modelDirectory);
        YoloVideoStreamJob started = await environment.StartAsync(HttpStatusCode.Accepted);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            environment.Coordinator,
            started.JobId,
            YoloVideoJobState.Starting);

        using HttpResponseMessage stopped = await environment.AdminClient.DeleteAsync(
            "/admin/vision/streams/" + started.JobId);
        Check(stopped.StatusCode == HttpStatusCode.OK, "cooperative stop status");
        string stoppedJson = await stopped.Content.ReadAsStringAsync();
        YoloVideoStreamJob terminal = JsonSerializer.Deserialize(
            stoppedJson,
            WebJson.Default.YoloVideoStreamJob)!;
        Check(terminal.State == YoloVideoJobState.Stopped && terminal.TerminalAt is not null,
            "cooperative stop terminal DTO");
        await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(10));
        Check(environment.Coordinator.ActiveJobCount == 0, "stop releases capacity");

        using HttpResponseMessage repeated = await environment.AdminClient.DeleteAsync(
            "/admin/vision/streams/" + started.JobId);
        Check(repeated.StatusCode == HttpStatusCode.OK &&
            string.Equals(stoppedJson, await repeated.Content.ReadAsStringAsync(), StringComparison.Ordinal),
            "retained terminal stop idempotence");

        YoloVideoSseAdmission snapshot = environment.Coordinator.OpenSseSubscription(
            started.JobId,
            hasCursor: false,
            cursorValues: []);
        string snapshotWire = System.Text.Encoding.UTF8.GetString(
            snapshot.Subscription!.InitialBytes[0]);
        Check(snapshotWire.StartsWith("event: complete\n", StringComparison.Ordinal) &&
            !snapshotWire.Contains("id:", StringComparison.Ordinal),
            "stopped terminal snapshot");
        environment.Coordinator.ReleaseSseSubscription(snapshot.Subscription!);

        using HttpResponseMessage missing = await environment.AdminClient.DeleteAsync(
            "/admin/vision/streams/missing");
        Check(missing.StatusCode == HttpStatusCode.NotFound, "unknown stop status");
    }

    private static async Task VerifyDeadlineAndTriggerLatchingAsync(string modelDirectory)
    {
        await using YoloVideoLiveTestEnvironment environment =
            await YoloVideoLiveTestEnvironment.CreateAsync(
                modelDirectory,
                ignoreCancellation: true);

        await VerifyDeadlineAsync(environment);
        await VerifyLimitLatchAsync(environment);
        await VerifyCancelLatchAsync(environment);
        await VerifyFailureOverrideAsync(environment);
    }

    private static async Task VerifyDeadlineAsync(YoloVideoLiveTestEnvironment environment)
    {
        using YoloVideoLiveCoordinator coordinator = CreateCoordinator(
            environment,
            new YoloVideoLiveLimits(1, 108_000, TimeSpan.FromHours(1)),
            YoloVideoLiveLifecycleOptions.Production with
            {
                StopDeadline = TimeSpan.FromMilliseconds(40),
            });
        await coordinator.StartAsync(CancellationToken.None);
        YoloVideoLiveStartResult start = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();

        YoloVideoLiveStopResult deadline = await coordinator.StopJobAsync(
            start.Job!.JobId,
            CancellationToken.None);
        Check(deadline.Status == YoloVideoLiveStopStatus.Accepted &&
            deadline.Job!.State == YoloVideoJobState.StopDeadlineExceeded,
            "stop deadline result");
        Check(coordinator.ActiveJobCount == 1, "deadline retains active capacity");
        YoloVideoLiveStopResult repeat = await coordinator.StopJobAsync(
            deadline.Job!.JobId,
            CancellationToken.None);
        Check(repeat.Status == YoloVideoLiveStopStatus.Accepted &&
            repeat.Job == deadline.Job,
            "deadline repeat result");

        worker.Complete();
        await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(10));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            start.Job.JobId,
            YoloVideoJobState.Stopped);
        Check((await coordinator.StopJobAsync(start.Job.JobId, CancellationToken.None)).Status ==
            YoloVideoLiveStopStatus.Completed,
            "eventual stop completion");
        await coordinator.StopAsync(CancellationToken.None);
    }

    private static async Task VerifyLimitLatchAsync(YoloVideoLiveTestEnvironment environment)
    {
        using YoloVideoLiveCoordinator coordinator = CreateCoordinator(
            environment,
            new YoloVideoLiveLimits(1, 1, TimeSpan.FromHours(1)),
            YoloVideoLiveLifecycleOptions.Production with
            {
                StopDeadline = TimeSpan.FromMilliseconds(40),
            });
        await coordinator.StartAsync(CancellationToken.None);
        YoloVideoLiveStartResult start = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();
        worker.PublishTransition(new YoloVideoSourceTransition(
            YoloVideoReadKind.Connected,
            1,
            0,
            YoloVideoReconnectReason.None,
            TimeSpan.Zero));
        worker.PublishFrame(YoloVideoSseReplayTests.CreateFrame(1, 1));
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            coordinator.GetJob(start.Job!.JobId)?.Statistics.FramesProcessed == 1);

        YoloVideoLiveStopResult stop = await coordinator.StopJobAsync(
            start.Job!.JobId,
            CancellationToken.None);
        Check(stop.Status == YoloVideoLiveStopStatus.Accepted &&
            stop.Job!.State == YoloVideoJobState.Running,
            "Limit trigger cannot become Stop");
        worker.Complete();
        await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(10));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            start.Job.JobId,
            YoloVideoJobState.LimitExceeded);
        await coordinator.StopAsync(CancellationToken.None);
    }

    private static async Task VerifyCancelLatchAsync(YoloVideoLiveTestEnvironment environment)
    {
        using YoloVideoLiveCoordinator coordinator = CreateCoordinator(
            environment,
            new YoloVideoLiveLimits(1, 108_000, TimeSpan.FromHours(1)),
            YoloVideoLiveLifecycleOptions.Production with
            {
                StopDeadline = TimeSpan.FromMilliseconds(40),
            });
        await coordinator.StartAsync(CancellationToken.None);
        YoloVideoLiveStartResult start = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();
        Task shutdown = coordinator.StopAsync(CancellationToken.None);
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            worker.CancellationToken.IsCancellationRequested);
        YoloVideoLiveStopResult stop = await coordinator.StopJobAsync(
            start.Job!.JobId,
            CancellationToken.None);
        Check(stop.Status == YoloVideoLiveStopStatus.Accepted &&
            stop.Job!.State != YoloVideoJobState.Stopping &&
            stop.Job.State != YoloVideoJobState.StopDeadlineExceeded,
            "Cancel trigger cannot become Stop");
        worker.Complete();
        await shutdown.WaitAsync(TimeSpan.FromSeconds(10));
        await YoloVideoLiveTestEnvironment.WaitForStateAsync(
            coordinator,
            start.Job.JobId,
            YoloVideoJobState.Cancelled);
    }

    private static async Task VerifyFailureOverrideAsync(YoloVideoLiveTestEnvironment environment)
    {
        using YoloVideoLiveCoordinator coordinator = CreateCoordinator(
            environment,
            new YoloVideoLiveLimits(1, 108_000, TimeSpan.FromHours(1)),
            YoloVideoLiveLifecycleOptions.Production with
            {
                StopDeadline = TimeSpan.FromSeconds(5),
            });
        await coordinator.StartAsync(CancellationToken.None);
        YoloVideoLiveStartResult start = await coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();
        Task<YoloVideoLiveStopResult> stopping = coordinator
            .StopJobAsync(start.Job!.JobId, CancellationToken.None)
            .AsTask();
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            worker.CancellationToken.IsCancellationRequested);
        worker.Fail(new YoloVideoSourceException(
            YoloVideoSourceError.DecodeError,
            isRetryable: false));
        YoloVideoLiveStopResult failed = await stopping.WaitAsync(TimeSpan.FromSeconds(10));
        Check(failed.Status == YoloVideoLiveStopStatus.Completed &&
            failed.Job!.State == YoloVideoJobState.Failed &&
            failed.Job.Error?.Code == "DecodeError",
            "teardown failure overrides Stop");
        await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(10));
        await coordinator.StopAsync(CancellationToken.None);
    }

    private static YoloVideoLiveCoordinator CreateCoordinator(
        YoloVideoLiveTestEnvironment environment,
        YoloVideoLiveLimits limits,
        YoloVideoLiveLifecycleOptions lifecycle) => new(
            environment.Services.GetRequiredService<YoloModelService>(),
            environment.Services.GetRequiredService<YoloVideoSourceConfigurationLoader>(),
            environment.Runner,
            environment.Services.GetRequiredService<IHostApplicationLifetime>(),
            TimeProvider.System,
            limits,
            lifecycle);

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Cooperative DELETE failed: " + message + ".");
    }
}
