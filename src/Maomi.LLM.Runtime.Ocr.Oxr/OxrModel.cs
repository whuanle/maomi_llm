using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

internal sealed class OxrProfile(GgufTensorInfo[] tensors, ReadOnlyMemory<byte> tokenizer)
    : ValidatedModelProfile(tensors, 256UL * 1024 * 1024, 0)
{
    public override string ProfileName => OxrRuntime.Profile;
    private ReadOnlyMemory<byte> _tokenizer = tokenizer;
    // The descriptor freezes tensor bindings and accounting. Its temporary companion
    // snapshot is transferred once to the admitted constants builder, so retaining
    // a disposed model descriptor does not retain the full tokenizer JSON buffer.
    internal ReadOnlyMemory<byte> TakeTokenizer()
    {
        var bytes = _tokenizer;
        if (bytes.IsEmpty) throw new InvalidOperationException("OXR tokenizer companion was already transferred.");
        _tokenizer = default; return bytes;
    }
}

internal sealed class OxrAdapter() : ModelAdapter<OxrProfile, OxrConstants>("maomioxr", 128L * 1024 * 1024, 16)
{
    public override string SafetensorsModelType => "oxr";
    protected override OxrProfile? Validate(ModelValidationContext context, CancellationToken ct)
    {
        try
        {
            var doc = context.Document;
            if (!BitConverter.IsLittleEndian || doc.FileFormat != ModelFileFormat.Safetensors || doc.Tensors.Count != 752 || doc.KnownWeightBytes != 3068756432)
                throw new InvalidDataException("Only the pinned little-endian OXR BF16 safetensors profile is supported.");
            using var schema = JsonDocument.Parse(Resource("tensors.json"));
            var rows = schema.RootElement.EnumerateObject().Where(p => p.Name != "__metadata__").OrderBy(p => p.Value.GetProperty("data_offsets")[0].GetUInt64()).ToArray();
            var byName = doc.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
            var bindings = new GgufTensorInfo[rows.Length];
            using var digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            byte[] buffer = new byte[1024 * 1024];
            for (int slot = 0; slot < rows.Length; slot++)
            {
                ct.ThrowIfCancellationRequested(); var row = rows[slot]; var expected = row.Value;
                if (!byName.TryGetValue(row.Name, out var tensor) || tensor.SourceDtype != "BF16" || tensor.Type != 0x10000 ||
                    tensor.RelativeOffset != expected.GetProperty("data_offsets")[0].GetUInt64() ||
                    tensor.ByteLength != expected.GetProperty("data_offsets")[1].GetUInt64() - tensor.RelativeOffset ||
                    !tensor.Dimensions.SequenceEqual(expected.GetProperty("shape").EnumerateArray().Select(d => d.GetUInt64()).Reverse()))
                    throw new InvalidDataException($"Pinned OXR tensor schema mismatch: {row.Name}.");
                bindings[slot] = tensor;
                for (long offset = 0; offset < (long)tensor.ByteLength!.Value;)
                {
                    int count = (int)Math.Min(buffer.Length, (long)tensor.ByteLength.Value - offset);
                    context.ReadTensorBytes(tensor, offset, buffer.AsSpan(0, count), ct);
                    digest.AppendData(buffer, 0, count); offset += count;
                }
            }
            if (Convert.ToHexStringLower(digest.GetHashAndReset()) != "68fe29a8250135b105fcfb2af308f2e9c6807ae9518e34e826af021adae4fe91")
                throw new InvalidDataException("Pinned OXR tensor payload digest mismatch.");
            ReadOnlyMemory<byte> tokenizer = default;
            using var companions = JsonDocument.Parse(Resource("companions.json"));
            foreach (var pin in companions.RootElement.EnumerateArray())
            {
                ct.ThrowIfCancellationRequested(); string name = pin.GetProperty("name").GetString()!;
                int length = pin.GetProperty("size").GetInt32(); var bytes = context.ReadCompanionFile(name, length, ct);
                if (bytes.Length != length || Convert.ToHexStringLower(SHA256.HashData(bytes.Span)) != pin.GetProperty("sha256").GetString())
                    throw new InvalidDataException($"Pinned OXR companion mismatch: {name}.");
                if (name == "tokenizer.json") tokenizer = bytes;
            }
            ct.ThrowIfCancellationRequested(); return new(bindings, tokenizer);
        }
        catch (InvalidDataException error)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile, "oxr.profile", null, error.Message); return null; }
    }
    protected override OxrConstants BuildConstants(OxrProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, ct);
    internal static byte[] Resource(string name)
    {
        using var stream = typeof(OxrAdapter).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.Ocr.Oxr.Resources." + name) ?? throw new InvalidOperationException("Missing OXR resource: " + name);
        using var memory = new MemoryStream(); stream.CopyTo(memory); return memory.ToArray();
    }
}

// Prompt inputs are six immutable, independently tokenized official strings. There is no arbitrary chat encoder.
// Output decoding covers every ordinary byte-BPE token and skips the tokenizer's declared special tokens.
internal sealed class OxrConstants : LoadedModelConstants
{
    private readonly Dictionary<string, int> _slots;
    private readonly byte[][] _pieces = new byte[151936][];
    private readonly int[][] _prompts = new int[6][];
    internal OxrConstants(OxrProfile profile, CancellationToken ct)
    {
        _slots = profile.Tensors.Select((t, slot) => (t.Name, slot)).ToDictionary(t => t.Name, t => t.slot, StringComparer.Ordinal);
        using var tokenizer = JsonDocument.Parse(profile.TakeTokenizer(), new JsonDocumentOptions { MaxDepth = 32 });
        Dictionary<int, byte> alphabet = new(256); int extra = 256;
        for (int b = 0; b < 256; b++) alphabet.Add(b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255 ? b : extra++, (byte)b);
        foreach (var row in tokenizer.RootElement.GetProperty("model").GetProperty("vocab").EnumerateObject())
        {
            ct.ThrowIfCancellationRequested(); byte[] piece = new byte[row.Name.Length]; int n = 0;
            foreach (char c in row.Name) piece[n++] = alphabet[c];
            _pieces[row.Value.GetInt32()] = piece;
        }
        foreach (var row in tokenizer.RootElement.GetProperty("added_tokens").EnumerateArray())
            if (!row.GetProperty("special").GetBoolean()) _pieces[row.GetProperty("id").GetInt32()] = Encoding.UTF8.GetBytes(row.GetProperty("content").GetString()!);
        using var prompts = JsonDocument.Parse(OxrAdapter.Resource("prompts.json"));
        foreach (var row in prompts.RootElement.GetProperty("tasks").EnumerateArray())
        {
            OxrTask task = row.GetProperty("task").GetString() switch
            { "text" => OxrTask.Text, "whole_page" => OxrTask.WholePage, "wholepage" => OxrTask.WholePage, "formula" => OxrTask.Formula, "table" => OxrTask.Table, "code" => OxrTask.Code, "chemical_structure" => OxrTask.ChemicalStructure, _ => throw new InvalidDataException("Unknown frozen OXR prompt.") };
            _prompts[(int)task] = row.GetProperty("one_atom_input_ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        }
        if (_prompts.Any(p => p is null)) throw new InvalidDataException("Missing fixed OXR task prompt.");
    }
    internal int Slot(string name) => _slots[name];
    internal int PromptLength(OxrTask task, int atoms) => checked(_prompts[(int)task].Length + atoms - 1);
    internal void Prompt(OxrTask task, int atoms, Span<int> destination)
    {
        var source = _prompts[(int)task]; int n = 0;
        foreach (int id in source)
        { if (id == -300) { destination.Slice(n, atoms).Fill(-300); n += atoms; } else destination[n++] = id; }
        if (n != destination.Length) throw new ArgumentException("Prompt destination extent.");
    }
    internal string Decode(ReadOnlySpan<int> ids)
    {
        int count = 0; foreach (int id in ids) { if ((uint)id >= _pieces.Length) throw new InvalidDataException("Generated token ID outside vocabulary."); count = checked(count + (_pieces[id]?.Length ?? 0)); }
        byte[] bytes = new byte[count]; int offset = 0;
        foreach (int id in ids) if (_pieces[id] is { } piece) { piece.CopyTo(bytes, offset); offset += piece.Length; }
        return Encoding.UTF8.GetString(bytes);
    }
    public override void Dispose() { Array.Clear(_pieces); _slots.Clear(); Array.Clear(_prompts); }
}
