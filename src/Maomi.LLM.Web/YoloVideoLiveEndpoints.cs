namespace Maomi.LLM.Web;

internal static class YoloVideoLiveEndpoints
{
    internal static void MapYoloVideoLive(this RouteGroupBuilder admin)
    {
        admin.MapPost("/vision/streams", StartAsync)
            .Produces<YoloVideoStreamJob>(StatusCodes.Status202Accepted)
            .Produces(StatusCodes.Status400BadRequest)
            .Produces(StatusCodes.Status404NotFound)
            .Produces(StatusCodes.Status409Conflict)
            .Produces(StatusCodes.Status429TooManyRequests)
            .WithSummary("启动一个已配置的 YOLO RTSP 视频检测任务");
        admin.MapGet("/vision/streams", (YoloVideoLiveCoordinator coordinator) =>
            Results.Ok(coordinator.ListJobs()))
            .Produces<YoloVideoStreamListResponse>(StatusCodes.Status200OK)
            .WithSummary("列出已配置 YOLO 视频任务状态");
        admin.MapDelete("/vision/streams/{jobId}", StopAsync)
            .Produces<YoloVideoStreamJob>(StatusCodes.Status200OK)
            .Produces<YoloVideoStreamJob>(StatusCodes.Status202Accepted)
            .Produces(StatusCodes.Status404NotFound)
            .WithSummary("停止一个已配置的 YOLO RTSP 视频检测任务");
    }

    internal static void MapYoloVideoLiveEvents(this RouteGroupBuilder api)
    {
        api.MapGet("/vision/streams/{jobId}/events", EventsAsync)
            .Produces(StatusCodes.Status200OK, contentType: "text/event-stream")
            .Produces(StatusCodes.Status400BadRequest)
            .Produces(StatusCodes.Status404NotFound)
            .Produces(StatusCodes.Status409Conflict)
            .Produces(StatusCodes.Status410Gone)
            .Produces(StatusCodes.Status429TooManyRequests)
            .WithSummary("重放并订阅 YOLO 视频检测任务事件");
    }

    private static async Task<IResult> StartAsync(
        YoloVideoStreamStartRequest request,
        YoloVideoLiveCoordinator coordinator,
        CancellationToken cancellationToken)
    {
        YoloVideoLiveStartResult result = await coordinator.StartJobAsync(
            request,
            cancellationToken);
        return result.Status switch
        {
            YoloVideoLiveStartStatus.Started => Results.Accepted(
                $"/admin/vision/streams/{result.Job!.JobId}",
                result.Job),
            YoloVideoLiveStartStatus.InvalidRequest => Results.BadRequest(),
            YoloVideoLiveStartStatus.NotFound => Results.NotFound(),
            YoloVideoLiveStartStatus.CapacityExceeded => Results.StatusCode(
                StatusCodes.Status429TooManyRequests),
            _ => Results.Conflict(),
        };
    }

    private static async Task<IResult> StopAsync(
        string jobId,
        YoloVideoLiveCoordinator coordinator,
        CancellationToken cancellationToken)
    {
        YoloVideoLiveStopResult result = await coordinator.StopJobAsync(
            jobId,
            cancellationToken);
        return result.Status switch
        {
            YoloVideoLiveStopStatus.Completed => Results.Ok(result.Job),
            YoloVideoLiveStopStatus.Accepted => Results.Accepted(
                $"/admin/vision/streams/{result.Job!.JobId}",
                result.Job),
            _ => Results.NotFound(),
        };
    }

    private static async Task EventsAsync(
        string jobId,
        HttpContext context,
        YoloVideoLiveCoordinator coordinator,
        CancellationToken cancellationToken)
    {
        bool hasCursor = context.Request.Headers.TryGetValue(
            "Last-Event-ID",
            out var cursorHeader);
        string[] cursorValues = hasCursor
            ? cursorHeader.Select(static value => value ?? string.Empty).ToArray()
            : [];
        YoloVideoSseAdmission admission = coordinator.OpenSseSubscription(
            jobId,
            hasCursor,
            cursorValues);
        if (admission.Subscription is null)
        {
            context.Response.StatusCode = admission.Status switch
            {
                YoloVideoSseAdmissionStatus.InvalidCursor => StatusCodes.Status400BadRequest,
                YoloVideoSseAdmissionStatus.NotFound => StatusCodes.Status404NotFound,
                YoloVideoSseAdmissionStatus.Gone => StatusCodes.Status410Gone,
                YoloVideoSseAdmissionStatus.CapacityExceeded =>
                    StatusCodes.Status429TooManyRequests,
                YoloVideoSseAdmissionStatus.Unavailable => StatusCodes.Status409Conflict,
                _ => throw new InvalidOperationException("The SSE admission has no subscription."),
            };
            return;
        }

        context.Response.StatusCode = StatusCodes.Status200OK;
        context.Response.ContentType = "text/event-stream; charset=utf-8";
        context.Response.Headers.CacheControl = "no-store";
        try
        {
            await context.Response.StartAsync(cancellationToken);
            await YoloVideoSseWriter.WriteAsync(
                admission.Subscription,
                context.Response,
                coordinator,
                cancellationToken);
        }
        catch
        {
            coordinator.ReleaseSseSubscription(admission.Subscription);
            throw;
        }
    }
}
