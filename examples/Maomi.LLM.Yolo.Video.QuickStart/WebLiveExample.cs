using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class WebLiveExample
{
    public static async Task<int> RunAsync(string[] values)
    {
        Dictionary<string, string> arguments = QuickStartSupport.ParseArguments(
            values,
            "--base-url",
            "--api-key",
            "--admin-key",
            "--source");
        Uri baseUri = QuickStartSupport.BaseUri(arguments);
        using var cancellation = QuickStartSupport.CreateConsoleCancellationSource();
        using var client = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        string? jobId = null;
        bool terminal = false;
        try
        {
            jobId = await StartAsync(client, baseUri, arguments, cancellation.Token);
            Uri events = QuickStartSupport.Endpoint(
                baseUri,
                $"v1/vision/streams/{Uri.EscapeDataString(jobId)}/events");
            using var request = new HttpRequestMessage(HttpMethod.Get, events);
            QuickStartSupport.SetBearer(request, arguments["--api-key"]);
            request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
            using HttpResponseMessage response = await client.SendAsync(
                request,
                HttpCompletionOption.ResponseHeadersRead,
                cancellation.Token);
            await QuickStartSupport.EnsureSuccessAsync(response, cancellation.Token);
            await using Stream responseStream = await response.Content.ReadAsStreamAsync(
                cancellation.Token);
            using var reader = new StreamReader(responseStream);
            bool succeeded;
            (terminal, succeeded) = await ReadSseAsync(reader, cancellation.Token);
            return succeeded ? 0 : 1;
        }
        finally
        {
            if (jobId is not null && !terminal)
                await StopAsync(client, baseUri, jobId, arguments["--admin-key"]);
        }
    }

    private static async Task<string> StartAsync(
        HttpClient client,
        Uri baseUri,
        IReadOnlyDictionary<string, string> arguments,
        CancellationToken cancellationToken)
    {
        Uri endpoint = QuickStartSupport.Endpoint(baseUri, "admin/vision/streams");
        string body = QuickStartSupport.Json(new QuickStartLiveStartRequest(arguments["--source"]));
        using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
        {
            Content = new StringContent(body, Encoding.UTF8, "application/json"),
        };
        QuickStartSupport.SetBearer(request, arguments["--admin-key"]);
        using HttpResponseMessage response = await client.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead,
            cancellationToken);
        await QuickStartSupport.EnsureSuccessAsync(response, cancellationToken);
        if ((int)response.StatusCode != 202)
            throw new HttpRequestException($"Expected HTTP 202 from live start, received {(int)response.StatusCode}.");
        await using Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken);
        using JsonDocument document = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken);
        string jobId = document.RootElement.GetProperty("jobId").GetString() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(jobId))
            throw new InvalidDataException("Live start response has no jobId.");
        return jobId;
    }

    private static async Task<(bool Terminal, bool Succeeded)> ReadSseAsync(
        StreamReader reader,
        CancellationToken cancellationToken)
    {
        string? eventName = null;
        string? eventId = null;
        var data = new List<string>();
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            if (line.StartsWith(':'))
                continue;
            if (line.Length == 0)
            {
                (bool terminal, bool succeeded) = Dispatch(eventName, eventId, data);
                if (terminal)
                    return (true, succeeded);
                eventName = null;
                eventId = null;
                data.Clear();
                continue;
            }

            int separator = line.IndexOf(':');
            string field = separator < 0 ? line : line[..separator];
            string value = separator < 0 ? string.Empty : line[(separator + 1)..];
            if (value.StartsWith(' '))
                value = value[1..];
            switch (field)
            {
                case "event":
                    eventName = value;
                    break;
                case "data":
                    data.Add(value);
                    break;
                case "id":
                    eventId = value;
                    break;
            }
        }

        (bool finalTerminal, bool finalSucceeded) = Dispatch(eventName, eventId, data);
        if (finalTerminal)
            return (true, finalSucceeded);
        throw new InvalidDataException("The SSE stream ended before a complete or error event.");
    }

    private static (bool Terminal, bool Succeeded) Dispatch(
        string? eventName,
        string? eventId,
        List<string> data)
    {
        if (data.Count == 0)
            return (false, false);
        if (eventName is not ("frame" or "state" or "complete" or "error"))
            throw new InvalidDataException($"Unknown SSE event: {eventName ?? "<missing>"}");
        if (eventId is not null && !long.TryParse(eventId, out long _))
            throw new InvalidDataException("SSE event id is not an integer.");

        string json = string.Join('\n', data);
        using JsonDocument document = JsonDocument.Parse(json);
        Console.WriteLine(json);
        return eventName switch
        {
            "complete" => (true, true),
            "error" => (true, false),
            _ => (false, false),
        };
    }

    private static async Task StopAsync(
        HttpClient client,
        Uri baseUri,
        string jobId,
        string adminKey)
    {
        try
        {
            Uri endpoint = QuickStartSupport.Endpoint(
                baseUri,
                $"admin/vision/streams/{Uri.EscapeDataString(jobId)}");
            using var request = new HttpRequestMessage(HttpMethod.Delete, endpoint);
            QuickStartSupport.SetBearer(request, adminKey);
            using HttpResponseMessage response = await client.SendAsync(request);
            await QuickStartSupport.EnsureSuccessAsync(response, CancellationToken.None);
            Console.Error.WriteLine($"Stop request completed with HTTP {(int)response.StatusCode}.");
        }
        catch (Exception error)
        {
            Console.Error.WriteLine($"Stop request failed: {error.Message}");
        }
    }
}
