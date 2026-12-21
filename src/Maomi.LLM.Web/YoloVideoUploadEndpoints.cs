namespace Maomi.LLM.Web;

internal static class YoloVideoUploadEndpoints
{
    internal static void MapYoloVideoUpload(this RouteGroupBuilder api)
    {
        api.MapPost(
                "/vision/video/detect",
                (HttpContext context, YoloVideoUploadService uploads) => uploads.ExecuteAsync(context))
            .Produces(StatusCodes.Status200OK, contentType: "application/x-ndjson")
            .Produces(StatusCodes.Status400BadRequest)
            .Produces(StatusCodes.Status404NotFound)
            .Produces(StatusCodes.Status408RequestTimeout)
            .Produces(StatusCodes.Status409Conflict)
            .Produces(StatusCodes.Status413PayloadTooLarge)
            .Produces(StatusCodes.Status415UnsupportedMediaType)
            .Produces(StatusCodes.Status429TooManyRequests)
            .Produces(StatusCodes.Status507InsufficientStorage)
            .WithSummary("上传本地 MP4 或 Matroska 视频并以 NDJSON 返回逐帧检测结果");
    }
}
