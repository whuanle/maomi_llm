using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Web;

internal static class YoloVideoWebJsonContractTests
{
    internal static void Run()
    {
        var box = new YoloBox(1, 2, 3, 4, 5, "person", 0.9f);
        var statistics = new YoloVideoWebStatistics(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        var job = new YoloVideoStreamJob(
            "job-1",
            "camera-1",
            "yolo11n",
            YoloVideoJobState.Queued,
            2,
            3,
            statistics,
            DateTimeOffset.Parse("2026-01-02T03:04:05+00:00"),
            null,
            null);

        string jobJson = JsonSerializer.Serialize(job, WebJson.Default.YoloVideoStreamJob);
        Check(jobJson.Contains("\"jobId\":\"job-1\"", StringComparison.Ordinal), "jobId name");
        Check(jobJson.Contains("\"sourceId\":\"camera-1\"", StringComparison.Ordinal), "sourceId name");
        Check(jobJson.Contains("\"connectionEpoch\":2", StringComparison.Ordinal), "connectionEpoch name");
        Check(jobJson.Contains("\"reconnectAttempt\":3", StringComparison.Ordinal), "reconnectAttempt name");
        Check(jobJson.Contains("\"state\":\"Queued\"", StringComparison.Ordinal), "state spelling");
        Check(jobJson.Contains("\"terminalAt\":null", StringComparison.Ordinal), "terminalAt emission");
        Check(jobJson.Contains("\"error\":null", StringComparison.Ordinal), "error emission");
        Check(!jobJson.Contains("\"JobId\"", StringComparison.Ordinal), "Pascal-case leak");

        var frame = new YoloVideoSseFrameData(4, 5, null, [box]);
        string frameJson = JsonSerializer.Serialize(frame, WebJson.Default.YoloVideoSseFrameData);
        Check(JsonEqualsPropertyNames(
            frameJson,
            ["sequenceNumber", "epoch", "presentationSeconds", "boxes"]), "frame SSE shape");
        Check(frameJson.Contains("\"presentationSeconds\":null", StringComparison.Ordinal), "nullable PTS");

        var state = new YoloVideoSseStateData(
            YoloVideoJobState.Reconnecting,
            5,
            2,
            YoloVideoReconnectReason.ReadTimeout,
            null);
        string stateJson = JsonSerializer.Serialize(state, WebJson.Default.YoloVideoSseStateData);
        Check(JsonEqualsPropertyNames(
            stateJson,
            ["state", "epoch", "attempt", "reason", "retryDelayMilliseconds"]), "state SSE shape");
        Check(stateJson.Contains("\"reason\":\"ReadTimeout\"", StringComparison.Ordinal), "reconnect spelling");
        Check(stateJson.Contains("\"retryDelayMilliseconds\":null", StringComparison.Ordinal), "retry null");

        var ndjsonFrame = new YoloVideoNdjsonFrame("frame", 1, 0, 0.5, [box]);
        string ndjsonJson = JsonSerializer.Serialize(ndjsonFrame, WebJson.Default.YoloVideoNdjsonFrame);
        Check(ndjsonJson.StartsWith("{\"kind\":\"frame\",", StringComparison.Ordinal), "NDJSON frame kind");
        Check(JsonSerializer.Serialize(
                new YoloVideoNdjsonComplete("complete", statistics),
                WebJson.Default.YoloVideoNdjsonComplete)
            .StartsWith("{\"kind\":\"complete\",", StringComparison.Ordinal), "NDJSON complete kind");
        Check(JsonSerializer.Serialize(
                new YoloVideoNdjsonError("error", new YoloVideoWebError("Failed", false)),
                WebJson.Default.YoloVideoNdjsonError)
            .StartsWith("{\"kind\":\"error\",", StringComparison.Ordinal), "NDJSON error kind");

        Console.WriteLine("PASS Web video wire contracts.");
    }

    private static bool JsonEqualsPropertyNames(string json, string[] expected)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        string[] actual = document.RootElement.EnumerateObject().Select(property => property.Name).ToArray();
        return actual.AsSpan().SequenceEqual(expected);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Web video JSON contract failed: " + message + ".");
    }
}
