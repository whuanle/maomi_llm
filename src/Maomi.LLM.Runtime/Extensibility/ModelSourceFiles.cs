using System.Text.Json;

namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Bounded companion reads; never resolves paths supplied by model metadata.</summary>
internal sealed class ModelSourceFiles(string? directory, long allowance)
{
    private long _charged;
    private FileStream Open(string name, int maximumBytes, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (directory is null) throw new EngineException(EngineError.InvalidModelSchema, "Companion files require a local safetensors path.", name);
        string[] parts = name.Replace('\\', '/').Split('/');
        if (string.IsNullOrWhiteSpace(name) || Path.IsPathRooted(name) || name.Contains(':') || parts.Any(p => p is "" or "." or ".."))
            throw new ArgumentException("Companion name must be a relative path without traversal.", nameof(name));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumBytes);
        ct.ThrowIfCancellationRequested();
        string path = directory;
        foreach (string part in parts)
        {
            path = Path.Combine(path, part);
            if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
                throw new EngineException(EngineError.IoError, "Companion files must not be symlinks or reparse points.", name);
        }
        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1,
            options: FileOptions.SequentialScan);
    }

    internal void Verify(ModelCompanion companion, CancellationToken ct)
    {
        if (ModelIntegrity.BufferBytes > allowance - _charged)
            throw new EngineException(EngineError.BudgetExceeded, "Insufficient companion verification allowance.", companion.Name);
        using var stream = Open(companion.Name, companion.Bytes, ct);
        if (stream.Length != companion.Bytes)
            throw new EngineException(EngineError.InvalidModelSchema, "Unexpected companion length.", companion.Name);
        try { ModelIntegrity.Verify(stream, companion.Sha256, ct, ModelIntegrity.BufferBytes); }
        catch (EngineException ex) when (ex.Code == EngineError.InvalidModelSchema)
        {
            throw new EngineException(ex.Code, $"Integrity check failed for {companion.Name}.", companion.Name, innerException: ex);
        }
    }

    internal byte[] Read(string name, int maximumBytes, CancellationToken ct)
    {
        using var stream = Open(name, maximumBytes, ct);
        if (!stream.CanRead || !stream.CanSeek) throw new EngineException(EngineError.IoError, "Companion must be readable and seekable.", name);
        long length = stream.Length;
        if (length > maximumBytes || length > Array.MaxLength) throw new EngineException(EngineError.LimitExceeded, "Companion file exceeds policy.", name);
        long charge = checked(length * 4 + 1024);
        if (charge > allowance - _charged) throw new EngineException(EngineError.BudgetExceeded, "Companion allocations exceed adapter validation allowance.", name);
        _charged += charge;
        byte[] bytes = new byte[(int)length];
        int offset = 0;
        while (offset < bytes.Length)
        {
            ct.ThrowIfCancellationRequested();
            int read = stream.Read(bytes.AsSpan(offset));
            if (read == 0) throw new EngineException(EngineError.TruncatedFile, "Companion file is truncated.", name, (ulong)offset);
            offset += read;
        }
        ct.ThrowIfCancellationRequested();
        return bytes;
    }

    internal static string? ReadModelType(string? directory, int maxBytes, CancellationToken ct, string configFile = "config.json")
    {
        if (directory is null) return null;
        if (configFile == "config.json" && !File.Exists(Path.Combine(directory, configFile))) return null;
        byte[] bytes = new ModelSourceFiles(directory, (long)maxBytes * 4 + 1024).Read(configFile, maxBytes, ct);
        try
        {
            using var doc = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 16 });
            if (doc.RootElement.ValueKind != JsonValueKind.Object) throw new JsonException("config must be an object.");
            HashSet<string> names = new(StringComparer.Ordinal);
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                ct.ThrowIfCancellationRequested();
                if (!names.Add(p.Name)) throw new JsonException("Duplicate config field.");
            }
            if (!doc.RootElement.TryGetProperty("model_type", out var value)) return null;
            if (value.ValueKind != JsonValueKind.String) throw new JsonException("model_type must be a string.");
            return value.GetString();
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException)
        { throw new EngineException(EngineError.InvalidModelSchema, "Invalid Hugging Face config.json.", "config.json", innerException: error); }
    }
}
