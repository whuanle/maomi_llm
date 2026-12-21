using Maomi.LLM.Web;
using Microsoft.Extensions.DependencyInjection;

internal static class YoloVideoShutdownTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        await using YoloVideoLiveTestEnvironment environment =
            await YoloVideoLiveTestEnvironment.CreateAsync(
                modelDirectory,
                ignoreCancellation: true);
        YoloVideoLiveStartResult start = await environment.Coordinator.StartJobAsync(
            new YoloVideoStreamStartRequest("camera-1"),
            CancellationToken.None);
        YoloVideoScriptedWorker worker = await environment.Runner.NextWorkerAsync();

        Task shutdown = environment.Host.StopAsync();
        await YoloVideoLiveTestEnvironment.WaitAsync(() =>
            worker.CancellationToken.IsCancellationRequested);
        await Task.Delay(100);
        Check(!shutdown.IsCompleted, "host waited for cooperative worker teardown");

        YoloModelLeaseResult lease = await environment.Services
            .GetRequiredService<YoloModelService>()
            .TryAcquireAsync("model-a", CancellationToken.None);
        Check(lease.Status == YoloModelLeaseStatus.Busy && lease.Lease is null,
            "model lease remains owned while video teardown runs");

        worker.Complete();
        await shutdown.WaitAsync(TimeSpan.FromSeconds(10));
        await worker.Disposed.WaitAsync(TimeSpan.FromSeconds(10));
        Check(environment.Coordinator.ActiveJobCount == 0, "shutdown releases video capacity");
        Check(environment.Coordinator.GetJob(start.Job!.JobId)?.State ==
            YoloVideoJobState.Cancelled,
            "shutdown preserves Cancel terminal state");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Video-first shutdown failed: " + message + ".");
    }
}
