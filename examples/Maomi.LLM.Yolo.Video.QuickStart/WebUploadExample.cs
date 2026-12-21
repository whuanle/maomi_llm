using System.Net.Http.Headers;
using System.Text.Json;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class WebUploadExample
{
    public static async Task<int> RunAsync(string[] values)
    {
        Dictionary<string, string> arguments = QuickStartSupport.ParseArguments(
            values,
            "--base-url",
            "--api-key",
            "--model",
            "--video");
        Uri baseUri = QuickStartSupport.BaseUri(arguments);
        string videoPath = QuickStartSupport.FullPath(arguments, "--video");
        string contentType = Path.GetExtension(videoPath).ToLowerInvariant() switch
        {
            ".mp4" => "video/mp4",
            ".mkv" => "video/x-matroska",
            _ => throw new ArgumentException("--video must be an .mp4 or .mkv file."),
        };

        string query = "model=" + Uri.EscapeDataString(arguments["--model"]);
        Uri endpoint = QuickStartSupport.Endpoint(baseUri, "v1/vision/video/detect", query);
        using var cancellation = QuickStartSupport.CreateConsoleCancellationSource();
        using var client = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        await using FileStream video = File.OpenRead(videoPath);
        using var request = new HttpRequestMessage(HttpMethod.Post, endpoint);
        QuickStartSupport.SetBearer(request, arguments["--api-key"]);
        request.Content = new StreamContent(video);
        request.Content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        request.Content.Headers.ContentLength = video.Length;

        using HttpResponseMessage response = await client.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead,
            cancellation.Token);
        await QuickStartSupport.EnsureSuccessAsync(response, cancellation.Token);
        await using Stream responseStream = await response.Content.ReadAsStreamAsync(
            cancellation.Token);
        using var reader = new StreamReader(responseStream);

        bool terminal = false;
        bool succeeded = false;
        while (await reader.ReadLineAsync(cancellation.Token) is { } line)
        {
            if (string.IsNullOrWhiteSpace(line))
                throw new InvalidDataException("The upload NDJSON stream contained a blank line.");
            using JsonDocument document = JsonDocument.Parse(line);
            string? kind = document.RootElement.GetProperty("kind").GetString();
            Console.WriteLine(line);
            terminal = kind is "complete" or "error";
            if (terminal)
                succeeded = kind == "complete";
        }

        if (!terminal)
            throw new InvalidDataException("The upload NDJSON stream ended without complete or error.");
        return succeeded ? 0 : 1;
    }
}
