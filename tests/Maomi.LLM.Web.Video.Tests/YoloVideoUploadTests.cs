using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

internal static class YoloVideoUploadTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(modelDirectory);
        string video = Path.Combine(AppContext.BaseDirectory, "fixtures", "video", "h264-1080p.mp4");
        byte[] bytes = await File.ReadAllBytesAsync(video);
        using HttpClient client = host.CreateClient();
        client.Timeout = TimeSpan.FromMinutes(2);
        using var request = new HttpRequestMessage(
            HttpMethod.Post,
            $"/v1/vision/video/detect?model={Uri.EscapeDataString(host.ModelId)}")
        {
            Content = new ByteArrayContent(bytes),
        };
        request.Content.Headers.ContentType = new MediaTypeHeaderValue("video/mp4");
        using HttpResponseMessage response = await client.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead);
        Check(response.StatusCode == HttpStatusCode.OK, "upload status");
        Check(response.Content.Headers.ContentType?.MediaType == "application/x-ndjson", "upload content type");
        string body = await response.Content.ReadAsStringAsync();
        string[] lines = body.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Check(lines.Length == 61, "60 frames plus completion");
        for (int index = 0; index < 60; index++)
        {
            using JsonDocument document = JsonDocument.Parse(lines[index]);
            Check(document.RootElement.GetProperty("kind").GetString() == "frame", "frame kind");
            Check(document.RootElement.TryGetProperty("sequenceNumber", out _), "frame sequence");
        }
        using (JsonDocument complete = JsonDocument.Parse(lines[^1]))
        {
            Check(complete.RootElement.GetProperty("kind").GetString() == "complete", "completion kind");
            Check(complete.RootElement.GetProperty("statistics").GetProperty("framesProcessed").GetInt64() == 60,
                "processed count");
        }
        Check(!body.Contains("complete\"", StringComparison.Ordinal) || body.EndsWith(lines[^1] + "\n", StringComparison.Ordinal),
            "single terminal record");
        Check(GetUploadFiles(host).Length == 0, "successful cleanup");
    }

    internal static string[] GetUploadFiles(WebVideoTestHost host) =>
        Directory.Exists(host.TempRoot) ? Directory.GetFiles(host.TempRoot) : [];

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Web video upload failed: " + message + ".");
    }
}
