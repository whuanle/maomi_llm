using System.Net.Http.Headers;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Yolo.Video.QuickStart;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        try
        {
            if (args.Length == 0)
            {
                PrintUsage();
                return 2;
            }

            return args[0] switch
            {
                "image" => ImageExample.Run(args[1..]),
                "file" => await FileExample.RunAsync(args[1..]),
                "rtsp" => await RtspExample.RunAsync(args[1..]),
                "web-upload" => await WebUploadExample.RunAsync(args[1..]),
                "web-live" => await WebLiveExample.RunAsync(args[1..]),
                _ => UnknownMode(args[0]),
            };
        }
        catch (OperationCanceledException)
        {
            Console.Error.WriteLine("QuickStart cancelled.");
            return 130;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine($"QuickStart failed: {error.Message}");
            return 1;
        }
    }

    private static int UnknownMode(string mode)
    {
        Console.Error.WriteLine($"Unknown mode: {mode}");
        PrintUsage();
        return 2;
    }

    private static void PrintUsage()
    {
        Console.Error.WriteLine(
            "Usage: Maomi.LLM.Yolo.Video.QuickStart image|file|rtsp|web-upload|web-live <options>");
    }
}

internal static class QuickStartSupport
{
    public static Dictionary<string, string> ParseArguments(
        string[] values,
        params string[] requiredNames)
    {
        if (values.Length % 2 != 0)
            throw new ArgumentException("Every option requires a value.");

        var allowed = new HashSet<string>(requiredNames, StringComparer.Ordinal);
        var parsed = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int index = 0; index < values.Length; index += 2)
        {
            string name = values[index];
            string value = values[index + 1];
            if (!allowed.Contains(name))
                throw new ArgumentException($"Unknown option: {name}");
            if (string.IsNullOrWhiteSpace(value))
                throw new ArgumentException($"Option {name} requires a non-empty value.");
            if (!parsed.TryAdd(name, value))
                throw new ArgumentException($"Option {name} is duplicated.");
        }

        foreach (string required in requiredNames)
        {
            if (!parsed.ContainsKey(required))
                throw new ArgumentException($"Missing option: {required}");
        }

        return parsed;
    }

    public static string FullPath(IReadOnlyDictionary<string, string> arguments, string name)
    {
        string path = Path.GetFullPath(arguments[name]);
        if (!File.Exists(path))
            throw new FileNotFoundException($"File for {name} does not exist.", path);
        return path;
    }

    public static string ModelDirectory(
        IReadOnlyDictionary<string, string> arguments)
    {
        string path = Path.GetFullPath(arguments["--model"]);
        if (!Directory.Exists(path))
            throw new DirectoryNotFoundException($"Model directory does not exist: {path}");
        return path;
    }

    public static Uri BaseUri(IReadOnlyDictionary<string, string> arguments)
    {
        if (!Uri.TryCreate(arguments["--base-url"], UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) ||
            !string.IsNullOrWhiteSpace(uri.UserInfo) ||
            !string.IsNullOrWhiteSpace(uri.Query) ||
            !string.IsNullOrWhiteSpace(uri.Fragment))
        {
            throw new ArgumentException("--base-url must be an HTTP(S) URL without user info, query, or fragment.");
        }

        return uri;
    }

    public static Uri Endpoint(Uri baseUri, string relativePath, string? query = null)
    {
        string rootPath = baseUri.AbsolutePath.TrimEnd('/');
        var builder = new UriBuilder(baseUri)
        {
            Path = rootPath + "/" + relativePath.TrimStart('/'),
            Query = query,
            Fragment = string.Empty,
        };
        return builder.Uri;
    }

    public static void SetBearer(HttpRequestMessage request, string key)
    {
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
    }

    public static CancellationTokenSource CreateConsoleCancellationSource()
    {
        var cancellation = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cancellation.Cancel();
        };
        return cancellation;
    }

    public static void WriteJson<T>(T value)
    {
        Console.WriteLine(Json(value));
    }

    public static string Json<T>(T value)
    {
        JsonTypeInfo<T> typeInfo = QuickStartJsonContext.Default.GetTypeInfo(typeof(T)) as JsonTypeInfo<T> ??
            throw new InvalidOperationException($"JSON output type is not registered: {typeof(T).FullName}");
        return JsonSerializer.Serialize(value, typeInfo);
    }

    public static async Task EnsureSuccessAsync(
        HttpResponseMessage response,
        CancellationToken cancellationToken)
    {
        if (response.IsSuccessStatusCode)
            return;

        string body = await response.Content.ReadAsStringAsync(cancellationToken);
        throw new HttpRequestException(
            $"HTTP {(int)response.StatusCode} ({response.ReasonPhrase}): {body}");
    }
}

internal sealed record QuickStartImageOutput(string Kind, string Image, IReadOnlyList<YoloBox> Boxes);
internal sealed record QuickStartCompleteOutput(string Kind, long FrameCount);
internal sealed record QuickStartFrameOutput(
    string Kind,
    long SequenceNumber,
    long Epoch,
    double? PresentationSeconds,
    IReadOnlyList<YoloBox> Boxes,
    TimeSpan QueueDelay,
    TimeSpan ProcessingDuration,
    TimeSpan DetectDuration,
    long FramesDroppedBefore);
internal sealed record QuickStartStateOutput(
    string Kind,
    YoloVideoReadKind State,
    long Epoch,
    int Attempt,
    YoloVideoReconnectReason Reason,
    double RetryDelayMilliseconds);
internal sealed record QuickStartLiveStartRequest(string SourceId);

[JsonSourceGenerationOptions(
    JsonSerializerDefaults.Web,
    GenerationMode = JsonSourceGenerationMode.Serialization)]
[JsonSerializable(typeof(QuickStartImageOutput))]
[JsonSerializable(typeof(QuickStartCompleteOutput))]
[JsonSerializable(typeof(QuickStartFrameOutput))]
[JsonSerializable(typeof(QuickStartStateOutput))]
[JsonSerializable(typeof(QuickStartLiveStartRequest))]
internal sealed partial class QuickStartJsonContext : JsonSerializerContext;
