using System.Diagnostics.CodeAnalysis;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Ocr.Pleias;

public sealed record PleiasRecognitionOptions
{
    public string Script { get; init; } = "auto";
    public bool? Handwriting { get; init; }
    public bool? SingleLine { get; init; }
    public bool IncludeFurniture { get; init; }
}

public sealed record PleiasRuntimeOptions
{
    public string PythonExecutable { get; init; } = "python";
    public string? PythonModulePath { get; init; }
    public int Threads { get; init; } = Math.Min(4, Environment.ProcessorCount);
    public bool NoArena { get; init; }
    public bool UseHandwritingEngram { get; init; }
    public TimeSpan StartupTimeout { get; init; } = TimeSpan.FromMinutes(2);
    public TimeSpan RequestTimeout { get; init; } = TimeSpan.FromMinutes(5);
    public PleiasRecognitionOptions Recognition { get; init; } = new();
}

public sealed class PleiasOcrResult
{
    internal PleiasOcrResult(string model, string page, string markdown, double latencySeconds,
        int[] sourceSize, JsonElement document)
    {
        Model = model;
        Page = page;
        Markdown = markdown;
        Latency = TimeSpan.FromSeconds(latencySeconds);
        SourceSize = Array.AsReadOnly(sourceSize);
        Document = document;
    }

    public string Model { get; }
    public string Page { get; }
    public string Markdown { get; }
    public TimeSpan Latency { get; }
    public IReadOnlyList<int> SourceSize { get; }
    public JsonElement Document { get; }
}

public sealed class PleiasOcrException : Exception
{
    public PleiasOcrException(string message) : base(message) { }
    public PleiasOcrException(string message, Exception innerException) : base(message, innerException) { }
}

public static class PleiasRuntime
{
    public static PleiasReader Load(string path, PleiasRuntimeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new();
        ValidateOptions(options);
        string bundle = ResolveBundleDirectory(path);
        ValidateBundle(bundle);
        return new PleiasReader(bundle, options, cancellationToken);
    }

    private static string ResolveBundleDirectory(string path)
    {
        string fullPath = Path.GetFullPath(path);
        if (File.Exists(fullPath))
        {
            if (!Path.GetFileName(fullPath).Equals("manifest.json", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Expected a Pleias model directory or manifest.json.", nameof(path));
            return Path.GetDirectoryName(fullPath)!;
        }

        if (!Directory.Exists(fullPath))
            throw new DirectoryNotFoundException($"Pleias model directory was not found: {fullPath}");
        if (File.Exists(Path.Combine(fullPath, "manifest.json"))) return fullPath;
        string onnx = Path.Combine(fullPath, "onnx");
        if (Directory.Exists(onnx) && File.Exists(Path.Combine(onnx, "manifest.json"))) return onnx;
        throw new FileNotFoundException("Pleias manifest.json was not found in the model directory.", fullPath);
    }

    [SuppressMessage("Maintainability", "CA1506", Justification = "Validation intentionally rejects malformed external model bundles early.")]
    private static void ValidateBundle(string bundle)
    {
        string manifestPath = Path.Combine(bundle, "manifest.json");
        using var manifestDocument = JsonDocument.Parse(File.ReadAllText(manifestPath));
        JsonElement manifest = manifestDocument.RootElement;
        if (!manifest.TryGetProperty("precision", out JsonElement precision) ||
            !precision.GetString()!.Equals("fp32", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Pleias requires an FP32 ONNX manifest.");
        if (!manifest.TryGetProperty("models", out JsonElement models) || models.ValueKind != JsonValueKind.Object ||
            !manifest.TryGetProperty("configs", out JsonElement configs) || configs.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Pleias manifest is missing models or configs.");

        var lazy = new HashSet<string>(StringComparer.Ordinal);
        if (manifest.TryGetProperty("lazy_models", out JsonElement lazyModels) && lazyModels.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in lazyModels.EnumerateArray())
            {
                string? name = item.GetString();
                if (name is not null) lazy.Add(name);
            }
        }

        string[] requiredModels = ["det", "orient2_page", "orient2_line", "rec_base", "route_v2_enc",
            "route_v2_page", "math_enc", "math_dec", "rel2"];
        foreach (string model in requiredModels)
        {
            if (!models.TryGetProperty(model, out JsonElement fileElement) ||
                fileElement.ValueKind != JsonValueKind.String)
                throw new InvalidDataException($"Pleias manifest is missing model '{model}'.");
            RequirePath(bundle, model, fileElement.GetString()!);
        }

        foreach (JsonProperty model in models.EnumerateObject())
        {
            if (lazy.Contains(model.Name)) continue;
            RequirePath(bundle, model.Name, model.Value.GetString() ??
                throw new InvalidDataException($"Pleias model '{model.Name}' has no path."));
        }

        foreach (string config in new[] { "vocabs", "math_config", "math_vocab", "pregate", "accept" })
        {
            if (!configs.TryGetProperty(config, out JsonElement fileElement) || fileElement.ValueKind != JsonValueKind.String)
                throw new InvalidDataException($"Pleias manifest is missing config '{config}'.");
            RequirePath(bundle, config, fileElement.GetString()!);
        }
        RequirePath(bundle, "rel2_gemb", models.GetProperty("rel2_gemb").GetString()!);
    }

    private static void RequirePath(string bundle, string name, string relativePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(relativePath);
        string full = Path.GetFullPath(Path.Combine(bundle, relativePath.Replace('/', Path.DirectorySeparatorChar)));
        string root = Path.GetFullPath(bundle) + Path.DirectorySeparatorChar;
        if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase) || !File.Exists(full))
            throw new FileNotFoundException($"Pleias manifest asset '{name}' was not found: {relativePath}", full);
    }

    private static void ValidateOptions(PleiasRuntimeOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.PythonExecutable);
        ArgumentOutOfRangeException.ThrowIfLessThan(options.Threads, 1);
        if (options.StartupTimeout <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(options.StartupTimeout));
        if (options.RequestTimeout <= TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(options.RequestTimeout));
        ValidateRecognitionOptions(options.Recognition);
    }

    internal static void ValidateRecognitionOptions(PleiasRecognitionOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string script = options.Script.Trim().ToLowerInvariant();
        if (script is not ("auto" or "base" or "latin" or "cjk" or "rtl" or "world"))
            throw new ArgumentOutOfRangeException(nameof(options.Script), "Use auto, latin/base, cjk, rtl or world.");
    }
}
