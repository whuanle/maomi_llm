using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Formats.Gguf;

// Source compatibility baseline only. No remote Python, pickle or model code is executed.
return Probe.Run(args);

internal static class Probe
{
    private static readonly Dictionary<string, (string Repo, string Revision, string Architecture)> Pins = new(StringComparer.Ordinal)
    {
        ["hy-mt3-1.8b"] = ("tencent/Hy-MT3-1.8B", "3e6f986e50bc409f31168973183bf653b236174d", "hunyuan_v1_dense"),
        ["plamo-3-translate-0.8b"] = ("pfnet/plamo-3-translate-0.8b", "81cf269eda669a128657aae7337fe6518eda772a", "plamo3"),
        ["index-translate-2b"] = ("IndexTeam/Index-Translate-2B", "9bc08445315723eb9b77d1b93505915eb03c3f01", "qwen3_5"),
        ["m2m100-418m"] = ("facebook/m2m100_418M", "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636", "m2m_100"),
        ["small100"] = ("alirezamsh/small100", "8ab680e26a596d2e3d2d2d17ae0f68df1037328c", "m2m_100")
    };
    internal static int Run(string[] args)
    {
        try
        {
            if (args.Length != 2) throw new ArgumentException("Usage: <catalog.lock.json> <output.json>");
            string catalog = Path.GetFullPath(args[0]), output = Path.GetFullPath(args[1]);
            using var document = JsonDocument.Parse(File.ReadAllBytes(catalog));
            var root = document.RootElement;
            Require(root.GetProperty("schemaVersion").GetInt32() == 1, "Catalog schema.");
            string modelsRoot = Path.GetFullPath(root.GetProperty("root").GetString()!);
            Require(!output.StartsWith(Path.TrimEndingDirectorySeparator(modelsRoot) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase), "Report must not overwrite source model assets.");
            Require(!string.Equals(catalog, output, StringComparison.OrdinalIgnoreCase), "Report must not overwrite its source catalog.");
            // A failed rerun must not leave a previous success report at the requested output path.
            if (File.Exists(output)) File.Delete(output);
            var entries = root.GetProperty("models"); Require(entries.GetArrayLength() == Pins.Count, "Five complete selected models are required.");
            HashSet<string> seen = []; List<ModelReport> reports = []; int checkedFiles = 0;
            foreach (var model in entries.EnumerateArray())
            {
                string id = model.GetProperty("id").GetString()!;
                Require(Pins.TryGetValue(id, out var pin) && seen.Add(id), $"Unknown or duplicate model: {id}");
                Require(model.GetProperty("repo").GetString() == pin.Repo && model.GetProperty("revision").GetString() == pin.Revision, $"Unpinned repository/revision: {id}");
                Require(model.GetProperty("downloadComplete").GetBoolean(), $"Incomplete download: {id}");
                string folder = Child(modelsRoot, id); HashSet<string> files = [];
                foreach (var file in model.GetProperty("files").EnumerateArray())
                {
                    string relative = file.GetProperty("file").GetString()!;
                    Require(files.Add(relative), $"Duplicate asset: {id}/{relative}");
                    string path = Child(folder, relative);
                    using var stream = File.OpenRead(path);
                    Require(stream.Length == file.GetProperty("bytes").GetInt64(), $"Asset size: {path}");
                    Require(Hex(SHA256.HashData(stream)) == file.GetProperty("sha256").GetString(), $"Full asset SHA256: {path}");
                    stream.Position = 0;
                    if (file.TryGetProperty("upstreamLfsSha256", out var lfs) && lfs.ValueKind == JsonValueKind.String)
                        Require(file.GetProperty("sha256").GetString() == lfs.GetString(), $"Upstream LFS SHA256: {path}");
                    else
                    {
                        using var git = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
                        git.AppendData(Encoding.ASCII.GetBytes($"blob {stream.Length}\0"));
                        byte[] chunk = new byte[65536]; int count;
                        while ((count = stream.Read(chunk)) != 0) git.AppendData(chunk.AsSpan(0, count));
                        Require(Hex(git.GetHashAndReset()) == file.GetProperty("upstreamGitBlob").GetString(), $"Pinned Git blob: {path}");
                    }
                    checkedFiles++;
                }
                Require(files.Contains("config.json") && files.Contains("README.md") && files.Any(f => f.Contains("tokenizer", StringComparison.Ordinal)), $"Missing required model metadata/tokenizer: {id}");
                using var config = JsonDocument.Parse(File.ReadAllBytes(Child(folder, "config.json")));
                Require(config.RootElement.GetProperty("model_type").GetString() == pin.Architecture, $"Model architecture changed: {id}");
                string weight = model.GetProperty("weightFile").GetString()!;
                Require(files.Contains(weight), $"Weight omitted from checked inventory: {id}");
                string weightPath = Child(folder, weight);
                var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024 });
                try
                {
                    var descriptor = loader.Inspect(weightPath);
                    bool safetensors = weight.EndsWith(".safetensors", StringComparison.Ordinal);
                    if (safetensors)
                    {
                        Require(descriptor.Capability.Format == FormatStatus.Valid && descriptor.Architecture == pin.Architecture && descriptor.Tensors.Count > 0,
                            $"Safetensors source/container baseline changed: {id}; {string.Join(';', descriptor.Capability.Issues.Select(i => i.Code))}");
                        ValidateSafetensorsHeader(weightPath, descriptor.Tensors.Count);
                    }
                    else Require(descriptor.Capability.Format == FormatStatus.Invalid, $"Raw PyTorch format was unexpectedly accepted: {id}");
                    EngineError? error = null;
                    try { using var unexpected = loader.Load(weightPath); }
                    catch (EngineException e) { error = e.Code; }
                    Require(error == (safetensors ? EngineError.UnsupportedArchitecture : EngineError.InvalidFormat), $"Source Load rejection baseline changed: {id}: {error}");
                    Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, $"Source probe leaked resources: {id}");
                    ulong parameters = 0; foreach (var tensor in descriptor.Tensors) parameters = checked(parameters + tensor.ElementCount);
                    reports.Add(new(id, pin.Repo, pin.Revision, descriptor, error!.Value, parameters, files.Count));
                    Console.WriteLine($"PASS {id}: files={files.Count}, format={descriptor.Capability.Format}, tensors={descriptor.Tensors.Count}, native=false ({error}), final resources=0");
                }
                finally { loader.CpuScheduler.Dispose(); }
            }
            Write(output, catalog, checkedFiles, reports);
            Console.WriteLine($"PASS assets/source-baseline: {reports.Count} models, {checkedFiles} full file hashes. Native inference remains unsupported.");
            return 0;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or ArgumentException or JsonException or EngineException or OverflowException)
        { Console.Error.WriteLine($"FAIL {e.GetType().Name}: {e.Message}"); return 1; }
    }
    private static void ValidateSafetensorsHeader(string path, int tensors)
    {
        using var stream = File.OpenRead(path); Span<byte> length = stackalloc byte[8]; stream.ReadExactly(length);
        ulong n = BinaryPrimitives.ReadUInt64LittleEndian(length); Require(n is > 0 and <= 16 * 1024 * 1024, "Safetensors header bound.");
        byte[] header = new byte[(int)n]; stream.ReadExactly(header); using var json = JsonDocument.Parse(header);
        Require(json.RootElement.EnumerateObject().Count(p => p.Name != "__metadata__") == tensors, "Core/header tensor count mismatch.");
    }
    private static string Child(string root, string relative)
    {
        string[] parts = relative.Replace('\\', '/').Split('/');
        Require(parts.Length > 0 && !Path.IsPathRooted(relative) && !relative.Contains(':') && parts.All(p => p.Length > 0 && p is not ("." or "..")), "Invalid asset relative path.");
        string path = root;
        foreach (string part in parts)
        {
            path = Path.Combine(path, part);
            Require(!File.Exists(path) && !Directory.Exists(path) || (File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, $"Reparse asset path: {path}");
        }
        return Path.GetFullPath(path);
    }
    private static void Write(string output, string catalog, int checkedFiles, List<ModelReport> rows)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        using var stream = File.Create(output); using var writer = new Utf8JsonWriter(stream, new() { Indented = true });
        writer.WriteStartObject(); writer.WriteString("scope", "assets-and-source-baseline-only"); writer.WriteBoolean("baselinePassed", true);
        writer.WriteBoolean("nativeInferenceSupported", false); writer.WriteString("catalog", catalog); writer.WriteNumber("verifiedFiles", checkedFiles);
        string core = Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Runtime.dll");
        writer.WriteString("coreSha256", File.Exists(core) ? HashFile(core) : null); writer.WriteStartArray("models");
        foreach (var r in rows)
        {
            writer.WriteStartObject(); writer.WriteString("id", r.Id); writer.WriteString("repo", r.Repo); writer.WriteString("revision", r.Revision);
            writer.WriteNumber("files", r.Files); writer.WriteString("format", r.Descriptor.Capability.Format.ToString());
            writer.WriteString("architecture", r.Descriptor.Architecture); writer.WriteString("loadError", r.Error.ToString());
            writer.WriteBoolean("nativeInferenceSupported", false); writer.WriteNumber("storedTensorElements", r.Parameters);
            writer.WriteNumber("controlledAfterProbeBytes", 0); writer.WriteStartArray("tensors");
            foreach (var t in r.Descriptor.Tensors)
            {
                writer.WriteStartObject(); writer.WriteString("name", t.Name); writer.WriteString("sourceDtype", t.SourceDtype);
                writer.WriteNumber("elements", t.ElementCount); writer.WriteStartArray("coreDimensions"); foreach (ulong d in t.Dimensions) writer.WriteNumberValue(d); writer.WriteEndArray(); writer.WriteEndObject();
            }
            writer.WriteEndArray(); writer.WriteEndObject();
        }
        writer.WriteEndArray(); writer.WriteEndObject();
    }
    private static string HashFile(string path) { using var stream = File.OpenRead(path); return Hex(SHA256.HashData(stream)); }
    private static string Hex(byte[] data) => Convert.ToHexStringLower(data);
    private static void Require(bool ok, string message) { if (!ok) throw new InvalidDataException(message); }
    private sealed record ModelReport(string Id, string Repo, string Revision, ModelDescriptor Descriptor, EngineError Error, ulong Parameters, int Files);
}
