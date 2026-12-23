using Maomi.LLM.Web;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

internal static class YoloAdmissionTests
{
    public static async Task RunAsync(string modelDirectory)
    {
        await CheckBodyAdmissionAsync(36, 1024);
        await CheckBodyAdmissionAsync(16, null);
        await using var host = await WebVideoTestHost.StartAsync(modelDirectory,
            new Dictionary<string, string?> { ["MAOMI_YOLO_MODEL_CONCURRENCY"] = "2" });
        var service = host.Services.GetRequiredService<YoloModelService>();
        var model = host.ModelId;
        using var first = (await service.TryAcquireAsync(model, default)).Lease!;
        using var second = (await service.TryAcquireAsync(model, default)).Lease!;
        if (first is null || second is null || (await service.TryAcquireAsync(model, default)).Lease != null)
            throw new InvalidOperationException("Expected two shared video slots.");

        using var cancellation = new CancellationTokenSource();
        var invalid = new YoloDetectRequest(model, "AAAA");
        var pending = service.Detect(invalid, cancellation.Token);
        if (pending.IsCompleted) throw new InvalidOperationException("Expected image to queue.");
        cancellation.Cancel();
        try
        {
            await pending;
            throw new InvalidOperationException("Queued request ignored caller cancellation.");
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }

        using var waiting = new CancellationTokenSource();
        var queued = Enumerable.Range(0, 32).Select(_ => service.Detect(invalid, waiting.Token)).ToArray();
        CheckStatus(await service.Detect(invalid, default), 429);
        waiting.Cancel();
        try { await Task.WhenAll(queued); }
        catch (OperationCanceledException) when (queued.All(task => task.IsCanceled)) { }

        using var byteLimit = new CancellationTokenSource();
        var large = new YoloDetectRequest(model, new string('A', 5 * 1024 * 1024));
        var largeQueue = Enumerable.Range(0, 6).Select(_ => service.Detect(large, byteLimit.Token)).ToArray();
        CheckStatus(await service.Detect(large, default), 429);
        byteLimit.Cancel();
        try { await Task.WhenAll(largeQueue); }
        catch (OperationCanceledException) when (largeQueue.All(task => task.IsCanceled)) { }

        CheckStatus(await service.Detect(invalid, default), 429);
        first.Dispose();
        first.Dispose();
        CheckStatus(await service.Detect(invalid, default), 400);
        using var recovered = (await service.TryAcquireAsync(model, default)).Lease;
        if (recovered is null) throw new InvalidOperationException("Lease lost after invalid image.");
        Console.WriteLine("PASS shared admission, timeout, cancellation, count and byte limits, recovery.");
    }

    private static async Task CheckBodyAdmissionAsync(int capacity, long? bytes)
    {
        var admission = new YoloImageAdmission();
        var pending = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Task Hold()
        {
            var request = new DefaultHttpContext();
            request.Request.ContentLength = bytes;
            return admission.InvokeAsync(request, _ => pending.Task);
        }

        Task[] active = Enumerable.Range(0, capacity).Select(_ => Hold()).ToArray();
        if (active.Any(item => item.IsCompleted))
            throw new InvalidOperationException("Rejected a body within the limit.");
        var rejected = new DefaultHttpContext();
        rejected.Request.ContentLength = bytes;
        await admission.InvokeAsync(rejected, _ => throw new InvalidOperationException("Read a rejected body."));
        if (rejected.Response.StatusCode != 429)
            throw new InvalidOperationException("Expected pre-binding overload response.");
        pending.SetResult();
        await Task.WhenAll(active);
        var recovered = new DefaultHttpContext();
        await admission.InvokeAsync(recovered, _ => Task.CompletedTask);
        if (recovered.Response.StatusCode != 200)
            throw new InvalidOperationException("Body reservation was not released.");
    }

    private static void CheckStatus(IResult result, int expected)
    {
        if ((result as IStatusCodeHttpResult)?.StatusCode != expected)
            throw new InvalidOperationException($"Expected HTTP {expected}.");
    }
}
