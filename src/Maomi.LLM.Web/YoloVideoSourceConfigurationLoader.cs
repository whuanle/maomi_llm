using System.Net;
using System.Text.Json;

namespace Maomi.LLM.Web;

internal sealed class YoloVideoSourceConfigurationLoader
{
    internal const string EnvironmentName = "MAOMI_YOLO_VIDEO_SOURCES";
    private const long MaximumConfigurationBytes = 1L << 20;

    private readonly string? _configuredPath;
    private readonly string _contentRoot;
    private readonly object _gate = new();
    private YoloVideoSourceConfiguration[]? _sources;

    public YoloVideoSourceConfigurationLoader(
        IConfiguration configuration,
        IHostEnvironment environment)
    {
        _configuredPath = configuration[EnvironmentName];
        _contentRoot = environment.ContentRootPath;
    }

    internal IReadOnlyList<YoloVideoSourceConfiguration> Load()
    {
        lock (_gate)
        {
            _sources ??= string.IsNullOrWhiteSpace(_configuredPath)
                ? []
                : LoadFromFile(_configuredPath, _contentRoot);
            return _sources;
        }
    }

    internal static YoloVideoSourceConfiguration[] LoadFromFile(
        string path,
        string? relativeRoot = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        string fullPath;
        byte[] bytes;
        try
        {
            fullPath = Path.GetFullPath(path, relativeRoot ?? AppContext.BaseDirectory);
            if (IsUncPath(fullPath))
                throw InvalidConfiguration();
            FileInfo file = new(fullPath);
            if (!file.Exists || file.Directory is null ||
                (file.Attributes & FileAttributes.ReparsePoint) != 0 ||
                file.Length is <= 0 or > MaximumConfigurationBytes)
                throw InvalidConfiguration();

            using FileStream stream = new(
                fullPath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                bufferSize: 4096,
                FileOptions.SequentialScan);
            bytes = new byte[checked((int)file.Length)];
            stream.ReadExactly(bytes);
            if ((new FileInfo(fullPath).Attributes & FileAttributes.ReparsePoint) != 0)
                throw InvalidConfiguration();
        }
        catch (InvalidOperationException)
        {
            throw;
        }
        catch (Exception error) when (error is ArgumentException or IOException or
            UnauthorizedAccessException or NotSupportedException or OverflowException)
        {
            throw InvalidConfiguration();
        }

        YoloVideoSourceConfigurationFile fileContract;
        try
        {
            using JsonDocument document = JsonDocument.Parse(bytes);
            AssertUniqueMembers(document.RootElement);
            fileContract = JsonSerializer.Deserialize(
                bytes,
                WebJson.Default.YoloVideoSourceConfigurationFile) ??
                throw InvalidConfiguration();
        }
        catch (JsonException)
        {
            throw InvalidConfiguration();
        }

        return Validate(fileContract);
    }

    private static YoloVideoSourceConfiguration[] Validate(
        YoloVideoSourceConfigurationFile file)
    {
        if (file.Sources is null || file.Sources.Length > 256)
            throw InvalidConfiguration();

        var identifiers = new HashSet<string>(StringComparer.Ordinal);
        foreach (YoloVideoSourceConfiguration source in file.Sources)
        {
            if (source is null ||
                string.IsNullOrWhiteSpace(source.Id) || source.Id.Length > 128 ||
                string.IsNullOrWhiteSpace(source.Model) || source.Model.Length > 255 ||
                !identifiers.Add(source.Id) ||
                !IsCanonicalLiteralRtspUri(source.Uri) ||
                source.TargetFps is double target &&
                    (!double.IsFinite(target) || target <= 0) ||
                source.MaximumFrameAgeMilliseconds <= 0 ||
                source.OpenTimeoutMilliseconds is < 1 or > 300_000 ||
                source.ReadTimeoutMilliseconds is < 1 or > 300_000 ||
                source.InitialReconnectDelayMilliseconds is < 0 or > 5_000 ||
                source.MaximumReconnectDelayMilliseconds is < 0 or > 5_000 ||
                source.MaximumReconnectDelayMilliseconds < source.InitialReconnectDelayMilliseconds ||
                source.MaximumReconnectAttempts is < 1 or > 1_000)
                throw InvalidConfiguration();
        }

        return file.Sources;
    }

    private static bool IsCanonicalLiteralRtspUri(string? value)
    {
        if (string.IsNullOrWhiteSpace(value) || value.Length > 4096 ||
            !value.StartsWith("rtsp://", StringComparison.Ordinal) ||
            value.Contains('%', StringComparison.Ordinal) ||
            value.Contains('\\', StringComparison.Ordinal) ||
            !Uri.TryCreate(value, UriKind.Absolute, out Uri? uri))
            return false;

        if (!uri.Scheme.Equals("rtsp", StringComparison.Ordinal) ||
            uri.HostNameType is not (UriHostNameType.IPv4 or UriHostNameType.IPv6) ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0 ||
            uri.Port is <= 0 or > 65535 ||
            !string.Equals(uri.AbsoluteUri, value, StringComparison.Ordinal))
            return false;

        string host = uri.Host.Trim('[', ']');
        if (!IPAddress.TryParse(host, out IPAddress? address))
            return false;
        return uri.HostNameType == UriHostNameType.IPv4
            ? address.AddressFamily == System.Net.Sockets.AddressFamily.InterNetwork
            : address.AddressFamily == System.Net.Sockets.AddressFamily.InterNetworkV6 &&
                address.ScopeId == 0;
    }

    private static void AssertUniqueMembers(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in element.EnumerateArray())
                AssertUniqueMembers(item);
            return;
        }
        if (element.ValueKind != JsonValueKind.Object)
            return;

        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty property in element.EnumerateObject())
        {
            if (!names.Add(property.Name))
                throw InvalidConfiguration();
            AssertUniqueMembers(property.Value);
        }
    }

    private static bool IsUncPath(string path) => path.StartsWith(
        "\\\\",
        StringComparison.Ordinal);

    private static InvalidOperationException InvalidConfiguration() => new(
        "MAOMI_YOLO_VIDEO_SOURCES is not a valid server-owned literal-IP source configuration.");
}
