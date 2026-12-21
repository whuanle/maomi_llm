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
}
