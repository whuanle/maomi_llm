using System.Text.Json;

namespace Maomi.LLM.Models;

/// <summary>Ready files load directly, Source files require export, Reference entries are benchmark inputs only.</summary>
public enum ModelKind { Ready, Source, Reference }

public sealed record ModelFile(string Path, long Bytes, string Sha256, Uri Url);

public sealed record ModelInfo(string Id, string Group, ModelKind Kind, Uri Repository,
    string Revision, string Entry, IReadOnlyList<ModelFile> Files,
    Uri? ModelScopeRepository = null, string ModelScopeRevision = "master")
{
    public long TotalBytes => Files.Sum(f => f.Bytes);
}

/// <summary>The catalog is embedded and does not require network access.</summary>
public static class ModelCatalog
{
    public static IReadOnlyList<ModelInfo> All { get; } = ReadCatalog();

    public static ModelInfo Get(string id)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        return All.FirstOrDefault(m => m.Id.Equals(id, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"Unknown model '{id}'. See ModelCatalog.All for valid IDs.", nameof(id));
    }

    private static IReadOnlyList<ModelInfo> ReadCatalog()
    {
        using var stream = typeof(ModelCatalog).Assembly.GetManifestResourceStream("catalog.json")!;
        using var json = JsonDocument.Parse(stream);
        var models = new List<ModelInfo>();
        foreach (var row in json.RootElement.EnumerateArray())
        {
            string Text(string key) => row.GetProperty(key).GetString()!;
            var files = new List<ModelFile>();
            Uri? modelScopeRepository = row.TryGetProperty("modelscope", out var modelScope)
                ? new Uri(modelScope.GetString()!, UriKind.Absolute)
                : null;
            string modelScopeRevision = row.TryGetProperty("modelscope_revision", out var modelScopeRevisionElement)
                ? modelScopeRevisionElement.GetString()!
                : "master";
            foreach (var file in row.GetProperty("files").EnumerateArray())
            {
                string path = file.GetProperty("path").GetString()!;
                string url = file.TryGetProperty("url", out var custom) ? custom.GetString()!
                    : Text("repository").Replace("/tree/", "/resolve/", StringComparison.Ordinal) + "/" + path;
                files.Add(new(path, file.GetProperty("bytes").GetInt64(),
                    file.GetProperty("sha256").GetString()!, new Uri(url, UriKind.Absolute)));
            }
            models.Add(new(Text("id"), Text("group"), Enum.Parse<ModelKind>(Text("kind")),
                new Uri(Text("repository")), Text("revision"), Text("entry"), files.AsReadOnly(),
                modelScopeRepository, modelScopeRevision));
        }
        return models.AsReadOnly();
    }
}
