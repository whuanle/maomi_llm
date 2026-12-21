using Maomi.LLM.Web;

internal static class YoloVideoSourceConfigurationTests
{
    internal static Task RunAsync()
    {
        string root = Path.Combine(
            Path.GetTempPath(),
            "maomi-web-video-config-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            VerifyValidConfiguration(root);
            VerifyInvalidConfiguration(root);
            Console.WriteLine("PASS strict YOLO video source configuration.");
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
        return Task.CompletedTask;
    }

    private static void VerifyValidConfiguration(string root)
    {
        string path = Write(root, "valid.json", ValidConfiguration());
        YoloVideoSourceConfiguration[] sources =
            YoloVideoSourceConfigurationLoader.LoadFromFile(path);
        Check(sources.Length == 1, "valid source count");
        Check(sources[0].Id == "camera-1" && sources[0].Model == "yolo11n" &&
            sources[0].Uri == "rtsp://127.0.0.1:8554/live", "valid source values");

        string ipv6 = ValidConfiguration().Replace(
            "rtsp://127.0.0.1:8554/live",
            "rtsp://[::1]:8554/live",
            StringComparison.Ordinal);
        string ipv6Path = Write(root, "valid-ipv6.json", ipv6);
        Check(YoloVideoSourceConfigurationLoader.LoadFromFile(ipv6Path).Length == 1,
            "literal IPv6 source");
    }

    private static void VerifyInvalidConfiguration(string root)
    {
        int sequence = 0;
        ExpectInvalid(root, ref sequence, "{}", "missing root member");
        ExpectInvalid(root, ref sequence,
            "{\"sources\":[],\"sources\":[]}", "duplicate root member");
        ExpectInvalid(root, ref sequence,
            "{\"unknown\":[],\"sources\":[]}", "unknown root member");
        ExpectInvalid(root, ref sequence,
            ValidConfiguration().Replace("\"sources\": [", "\"sources\": [\n    {\"extra\":true},", StringComparison.Ordinal),
            "unknown source member");
        ExpectInvalid(root, ref sequence,
            ValidConfiguration().Replace("\"id\": \"camera-1\",", "\"id\": \"camera-1\",\n      \"id\": \"camera-1\",", StringComparison.Ordinal),
            "duplicate nested member");
        ExpectInvalid(root, ref sequence,
            ValidConfiguration().Replace("\"model\": \"yolo11n\"", "\"model\": \"\"", StringComparison.Ordinal),
            "missing model");
        ExpectInvalid(root, ref sequence,
            ValidConfiguration().Replace(
                "\n  ]\n}",
                ",\n    " + SourceObject() + "\n  ]\n}",
                StringComparison.Ordinal),
            "duplicate source ID");

        foreach (string uri in new[]
        {
            "rtsp://localhost:8554/live",
            "rtsp://camera.example:8554/live",
            "rtsp://user:password@127.0.0.1:8554/live",
            "rtsp://[fe80::1%25eth0]:8554/live",
            "rtsp://127.0.0.1:8554/live?redirect=1",
            "rtsp://127.0.0.1:8554/live#fragment",
            "http://127.0.0.1:8554/live",
            "RTSP://127.0.0.1:8554/live",
            "rtsp://127.1:8554/live",
        })
        {
            string json = ValidConfiguration().Replace(
                "rtsp://127.0.0.1:8554/live",
                uri,
                StringComparison.Ordinal);
            ExpectInvalid(root, ref sequence, json, "literal RTSP URI " + sequence);
        }

        foreach ((string From, string To) invalid in new[]
        {
            ("\"targetFps\": 5", "\"targetFps\": 0"),
            ("\"maximumFrameAgeMilliseconds\": 750", "\"maximumFrameAgeMilliseconds\": 0"),
            ("\"openTimeoutMilliseconds\": 10000", "\"openTimeoutMilliseconds\": 0"),
            ("\"readTimeoutMilliseconds\": 5000", "\"readTimeoutMilliseconds\": 300001"),
            ("\"initialReconnectDelayMilliseconds\": 250", "\"initialReconnectDelayMilliseconds\": -1"),
            ("\"maximumReconnectDelayMilliseconds\": 5000", "\"maximumReconnectDelayMilliseconds\": 5001"),
            ("\"maximumReconnectAttempts\": 8", "\"maximumReconnectAttempts\": 0"),
            ("\"maximumReconnectDelayMilliseconds\": 5000", "\"maximumReconnectDelayMilliseconds\": 200"),
        })
        {
            ExpectInvalid(
                root,
                ref sequence,
                ValidConfiguration().Replace(invalid.From, invalid.To, StringComparison.Ordinal),
                "invalid range " + sequence);
        }

        ExpectInvalidPath(Path.Combine(root, "missing.json"));
        ExpectInvalidPath(root);
    }

    private static void ExpectInvalid(
        string root,
        ref int sequence,
        string json,
        string description)
    {
        string path = Write(root, $"invalid-{sequence++}.json", json);
        try
        {
            YoloVideoSourceConfigurationLoader.LoadFromFile(path);
        }
        catch (InvalidOperationException error)
        {
            Check(!error.ToString().Contains("127.0.0.1", StringComparison.Ordinal) &&
                !error.ToString().Contains(path, StringComparison.Ordinal),
                "redacted configuration diagnostic");
            return;
        }
        throw new InvalidOperationException("Strict configuration accepted " + description + ".");
    }

    private static void ExpectInvalidPath(string path)
    {
        try
        {
            YoloVideoSourceConfigurationLoader.LoadFromFile(path);
        }
        catch (InvalidOperationException)
        {
            return;
        }
        throw new InvalidOperationException("Strict configuration accepted a non-regular file.");
    }

    private static string Write(string root, string name, string contents)
    {
        string path = Path.Combine(root, name);
        File.WriteAllText(path, contents);
        return path;
    }

    private static string ValidConfiguration() => """
        {
          "sources": [
            {
              "id": "camera-1",
              "model": "yolo11n",
              "uri": "rtsp://127.0.0.1:8554/live",
              "targetFps": 5,
              "maximumFrameAgeMilliseconds": 750,
              "openTimeoutMilliseconds": 10000,
              "readTimeoutMilliseconds": 5000,
              "initialReconnectDelayMilliseconds": 250,
              "maximumReconnectDelayMilliseconds": 5000,
              "maximumReconnectAttempts": 8,
              "applyJitter": false
            }
          ]
        }
        """;

    private static string SourceObject() => """
        {
          "id": "camera-1",
          "model": "yolo11n",
          "uri": "rtsp://127.0.0.1:8554/live",
          "targetFps": 5,
          "maximumFrameAgeMilliseconds": 750,
          "openTimeoutMilliseconds": 10000,
          "readTimeoutMilliseconds": 5000,
          "initialReconnectDelayMilliseconds": 250,
          "maximumReconnectDelayMilliseconds": 5000,
          "maximumReconnectAttempts": 8,
          "applyJitter": false
        }
        """;

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Strict source configuration failed: " + message + ".");
    }
}
