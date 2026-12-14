using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Maomi.LLM.RealModel.Tests;

internal sealed class RealAssetContext(string assetsRoot, string modelsRoot, TextWriter output, string? fixturesRoot = null)
{
    internal string AssetsRoot { get; } = Path.GetFullPath(assetsRoot);
    internal string ModelsRoot { get; } = Path.GetFullPath(modelsRoot);
    internal string FixturesRoot { get; } = Path.GetFullPath(fixturesRoot ?? "tests/fixtures");
    internal string Fixture(string relative) => Resolve(FixturesRoot, relative);
    internal TextWriter Output { get; } = output;
    internal string Asset(string relative) => Resolve(AssetsRoot, relative);
    internal string Model(string relative) => Resolve(ModelsRoot, relative);

    internal static string Resolve(string root, string relative)
    {
        // Apply the same rules on Windows and Unix, including Windows drive/UNC forms.
        if (string.IsNullOrEmpty(relative) || relative.IndexOf('\0') >= 0)
            throw new InvalidDataException($"Invalid relative path under {root}: '{relative}'");
        string normalized = relative.Replace('\\', '/');
        string[] parts = normalized.Split('/');
        if (normalized.StartsWith('/') || normalized.Contains(':') || Path.IsPathRooted(normalized)
            || parts.Any(p => p is "" or "." or ".." || p.EndsWith(' ') || p.EndsWith('.')))
            throw new InvalidDataException($"Rejected relative path under {root}: '{relative}'");
        string canonicalRoot = Path.GetFullPath(root);
        string destination = Path.GetFullPath(Path.Combine(canonicalRoot, Path.Combine(parts)));
        string prefix = Path.EndsInDirectorySeparator(canonicalRoot) ? canonicalRoot : canonicalRoot + Path.DirectorySeparatorChar;
        if (!destination.StartsWith(prefix, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new InvalidDataException($"Path escapes explicit root: {destination}");
        // A lexical child must not escape through a junction or symlink inside that root.
        string current = canonicalRoot;
        foreach (string part in parts)
        {
            current = Path.Combine(current, part);
            if ((File.Exists(current) || Directory.Exists(current))
                && (File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                throw new InvalidDataException($"Reparse path is forbidden: {current}");
        }
        return destination;
    }

    internal static FileStream OpenRead(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException($"Required asset missing: {path}", path);
        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, FileOptions.SequentialScan);
    }

    internal static void Verify(FileStream stream, string path, long expectedBytes, string sha256)
    {
        if (expectedBytes < 0 || stream.Length != expectedBytes)
            throw new InvalidDataException($"Length mismatch: {path}; expected={expectedBytes}, actual={stream.Length}");
        if (sha256.Length != 64 || !sha256.All(Uri.IsHexDigit))
            throw new InvalidDataException($"Invalid SHA256: {path}");
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] chunk = new byte[65536];
        int count;
        while ((count = stream.Read(chunk)) != 0) hash.AppendData(chunk, 0, count);
        string actual = Convert.ToHexStringLower(hash.GetHashAndReset());
        if (!actual.Equals(sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"SHA256 mismatch: {path}; expected={sha256}, actual={actual}");
        stream.Position = 0;
    }

    internal static void VerifyFile(string path, long bytes, string sha256)
    {
        using var stream = OpenRead(path);
        Verify(stream, path, bytes, sha256);
    }

    internal static T ReadJson<T>(string path, JsonTypeInfo<T> type, int maximumBytes = 16 * 1024 * 1024)
    {
        using var stream = OpenRead(path);
        if (stream.Length > maximumBytes) throw new InvalidDataException($"JSON size limit {maximumBytes}: {path}");
        try { return JsonSerializer.Deserialize(stream, type) ?? throw new InvalidDataException($"Null JSON: {path}"); }
        catch (JsonException ex) { throw new InvalidDataException($"Invalid bounded JSON: {path}; {ex.Message}", ex); }
    }
}

internal sealed class Inventory
{
    public int Version { get; set; }
    public string Command { get; set; } = "";
    public Attribution[] Sources { get; set; } = [];
    public Supersession[] Supersessions { get; set; } = [];
    public InventoryFile[] Files { get; set; } = [];
}
internal sealed class Supersession
{
    public string Path { get; set; } = "";
    public long Bytes { get; set; }
    public string OriginalSha256 { get; set; } = "";
    public string CurrentSha256 { get; set; } = "";
    public string Reason { get; set; } = "";
    public string FinalF16Sha256 { get; set; } = "";
    public string FinalQ8Sha256 { get; set; } = "";
}
internal sealed class Attribution
{
    public string Repository { get; set; } = "";
    public string Revision { get; set; } = "";
    public string License { get; set; } = "";
    public string Evidence { get; set; } = "";
}
internal sealed class InventoryFile
{
    public string Root { get; set; } = "";
    public string Path { get; set; } = "";
    public long Bytes { get; set; }
    public string Sha256 { get; set; } = "";
}
internal sealed class FrozenIndex { public InventoryFile[] Files { get; set; } = []; }
internal sealed class ArrayEntry
{
    public string Name { get; set; } = "";
    public string Path { get; set; } = "";
    public long[] Shape { get; set; } = [];
    public string Dtype { get; set; } = "";
    public long Bytes { get; set; }
    public string Sha256 { get; set; } = "";
}
internal sealed class FixtureArray
{
    public string File { get; set; } = "";
    public long[] Shape { get; set; } = [];
    public string Dtype { get; set; } = "";
    public string Sha256 { get; set; } = "";
}
internal sealed class TranslationFixture
{
    public FixtureArray EncoderFinal { get; set; } = new();
    public FixtureArray EncoderEmbeddingPosition { get; set; } = new();
    [JsonPropertyName("encoder_layer0")]
    public FixtureArray EncoderLayer0 { get; set; } = new();
    public FixtureArray DecoderFirstHidden { get; set; } = new();
    public FixtureArray DecoderFirstLogits { get; set; } = new();
    public FixtureArray SecondStepLogits { get; set; } = new();
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower, MaxDepth = 64,
    GenerationMode = JsonSourceGenerationMode.Metadata)]
[JsonSerializable(typeof(Inventory))]
[JsonSerializable(typeof(FrozenIndex))]
[JsonSerializable(typeof(ArrayEntry[]))]
[JsonSerializable(typeof(TranslationFixture))]
internal partial class AssetJsonContext : JsonSerializerContext;
