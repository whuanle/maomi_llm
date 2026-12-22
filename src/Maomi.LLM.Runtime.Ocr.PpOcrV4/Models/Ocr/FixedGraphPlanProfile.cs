using Maomi.LLM.Runtime.Extensibility;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using static Maomi.LLM.Runtime.Models.Ocr.PaddleCtc.PaddleGraphCompiler;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

// The SHA guard is the registration boundary: there is no arbitrary graph registration.
// Parsing/compilation during Inspect is temporary. Load rebuilds the accounted immutable
// nodes after the model reservation has been resized to resident bytes.
internal sealed class FixedGraphPlanProfile : ValidatedModelProfile
{
    internal const string Rec = "maomi.ppocrv4.rec.f32.v1", Det320 = "maomi.ppocrv4.det320.f32.v2", Det640 = "maomi.ppocrv4.det640.f32.v2";
    private const string Plan320 = "maomi.ppocrv4.det320.f32.v1", Plan640 = "maomi.ppocrv4.det640.f32.v1";
    private const string EmptyRoi = "p2o.helper.constant.141";
    private readonly string _json;
    private readonly int _workspace;
    private readonly ChannelsLastPlan.Layout _layout;
    private readonly GgufValue? _characters;
    internal const int RecognitionScratchBytes = 48 * 320 * 3;
    // Covers bounded <=40-character result construction while the operation owns it.
    // After publication, immutable snapshots are caller-owned and do not retain admission.
    internal const ulong RecognitionResultAllowanceBytes = 4096;
    internal const ulong DictionaryAllowanceBytes = 262144;
    internal const ulong ProjectionAllowanceBytes = 256UL + sizeof(float) * (120UL + 1) * 6625;
    private FixedGraphPlanProfile(string profile, string json, GgufTensorInfo[] tensors, int workspace, GgufValue? characters,
        ChannelsLastPlan.Layout layout) : base(tensors, checked(2 * 1024 * 1024UL + layout.ConstantBytes +
            (profile == Rec ? DictionaryAllowanceBytes + ProjectionAllowanceBytes : 0)), checked((ulong)(workspace + (profile == Rec ? RecognitionScratchBytes : 0)) + 63 + 256 + (profile == Rec ? RecognitionResultAllowanceBytes : 0)))
    { Profile = profile; _json = json; _workspace = workspace; _characters = characters; _layout = layout; }
    internal string Profile { get; }
    // <= 574 values, 365 nodes, 5 inputs/rank, bounded names/arrays/lifetime wrappers.
    // 2 MiB covers retained compiled storage and profile slot headers, independently of
    // directory/metadata already charged by the GGUF reader. The packed recognition head is charged separately.
    internal int WorkspaceCapacity => _workspace;
    internal int SessionCapacity => checked(_workspace + (Profile == Rec ? RecognitionScratchBytes : 0));
    internal FixedGraphConstants BuildConstants(ModelLoadContext context, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested(); var graph = Compile(_json, Profile, ct);
        if (graph.Plan.PeakWorkspaceBytes != _workspace) throw new InvalidDataException("Frozen OCR workspace drift.");
        // Resident admission includes the complete owned dictionary array/string allowance before allocation.
        string[]? characters = _characters is null ? null : new string[6625];
        if (characters is not null) for (int i = 0; i < characters.Length; i++) { ct.ThrowIfCancellationRequested(); characters[i] = (string)_characters!.Items[i].Value; }
        if (Profile == Rec && CtcProjection.Reservation(graph) != ProjectionAllowanceBytes)
            throw new InvalidDataException("Frozen projection dimensions changed.");
        var region = _layout.End > 0 ? new ChannelsLastPlan(graph, _layout, context, ct, compactMinimumChannels: 64, compactMaximumPixels: 4096) : null;
        if (Profile == Rec)
        {
            // The seven pointwise operations are layout independent. Only the
            // strict NCHW convolution needs compact-column scratch planning.
            ClippedSwish.Prepare(graph, context, ct);
            if (region is null) graph.PreparePointwise(ct);
        }
        return new FixedGraphConstants(graph, characters, Profile == Rec ? CtcProjection.Create(graph, context, ct) : null, region);
    }

    internal static FixedGraphPlanProfile? Validate(ModelValidationContext context, ModelDiagnostics issues, CancellationToken ct)
    {
        GgufDocument doc=context.Document;
        string? profile = Text(doc, "maomi.profile");
        if (profile is not (Rec or Det320 or Det640)) { issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "Only the frozen recognition v1 and detector v2 profiles are recognized."); return null; }
        if (doc.Metadata.TryGetValue("maomi.schema_version", out var version) && version.Type == GgufValueType.UInt32 && (uint)version.Value != (profile == Rec ? 1U : 2U)) { issues.Add(EngineError.UnsupportedProfile, "maomi.schema_version", null, "Unknown OCR version."); return null; }
        try
        {
            ct.ThrowIfCancellationRequested();
            if (profile != Rec && version is null) Invalid("Missing detector schema version 2.");
            if (version is not null && version.Type != GgufValueType.UInt32) Invalid("maomi.schema_version");
            if (!BitConverter.IsLittleEndian || Text(doc, "general.architecture") != "maomippocrv4") Invalid("architecture");
            var pin = Pins(profile);
            string json = Text(doc, "maomi.execution_plan") ?? throw new InvalidDataException("Missing plan.");
            // No JSON object is allocated before the exact embedded bytes hit the compiled whitelist.
            if (json.Length > 230000 || Encoding.UTF8.GetByteCount(json) != pin.Length || Hash(json) != pin.Hash || Text(doc, "maomi.execution_plan_sha256") != pin.Hash) Invalid("execution_plan SHA256");
            if (Text(doc, "maomi.source_sha256") != pin.Source) Invalid("source_sha256");
            string mapText = Text(doc, "maomi.tensor_map") ?? throw new InvalidDataException("Missing tensor map.");
            string integerText = Text(doc, "maomi.integer_constants") ?? throw new InvalidDataException("Missing integer constants.");
            string mapPin = profile == Rec ? "05180a03ae599b41be3cb3995515fe8ccc26dbb77f515d8a93e2c11be0a15f60" : "42db1e9c50450c5a46e4a9d9cbbd8854c874134e08a73419adcbe731b7102b88";
            if (mapText.Length > 20000 || Hash(mapText) != mapPin || integerText.Length > 4096) Invalid("tensor_map");
            string emptyText = profile == Rec ? "{}" : Text(doc, "maomi.empty_constants") ?? throw new InvalidDataException("Missing empty constants.");
            if (profile == Rec && doc.Metadata.ContainsKey("maomi.empty_constants") || profile != Rec && (emptyText.Length > 256 || Hash(emptyText) != "55b1a5c01cea6c4f0d8a99d2a333a9910a541d4fc026575e5ea2e4969bcb5782")) Invalid("empty_constants");
            using var empties = Parse(emptyText);
            using var plan = Parse(json); using var map = Parse(mapText); using var integers = Parse(integerText);
            var constants = plan.RootElement.GetProperty("constants");
            if (map.RootElement.EnumerateObject().Count() != constants.EnumerateObject().Count()) Invalid("constant count");
            List<GgufTensorInfo> slots = []; int integerCount = 0, emptyCount = 0;
            Span<byte> small = stackalloc byte[128];
            byte[] weightBuffer = new byte[65536];
            using var weightHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            foreach (var c in constants.EnumerateObject())
            {
                ct.ThrowIfCancellationRequested(); var entry = c.Value; Fields(entry, "dtype", "shape", "sha256", "values");
                int[] shape = Shape(entry.GetProperty("shape")); int count = TensorTransformKernels.Count(shape); var binding = map.RootElement.GetProperty(c.Name);
                string dtype = entry.GetProperty("dtype").GetString()!;
                if (binding.GetProperty("source_dtype").GetString() != dtype || !Shape(binding.GetProperty("logical_shape")).SequenceEqual(shape)) Invalid(c.Name);
                if (dtype == "int64")
                {
                    integerCount++; Fields(binding, "integer_metadata", "logical_shape", "source_dtype"); if (binding.GetProperty("integer_metadata").GetString() != c.Name || count > 16) Invalid(c.Name);
                    var integer = integers.RootElement.GetProperty(c.Name); Fields(integer, "dtype", "logical_shape", "values");
                    if (integer.GetProperty("dtype").GetString() != "int64" || !Shape(integer.GetProperty("logical_shape")).SequenceEqual(shape)) Invalid(c.Name);
                    long[] expected = LongValues(entry.GetProperty("values")), actual = LongValues(integer.GetProperty("values"));
                    if (expected.Length != count || !expected.SequenceEqual(actual)) Invalid(c.Name);
                    for (int i = 0; i < count; i++) BinaryPrimitives.WriteInt64LittleEndian(small.Slice(i * 8, 8), actual[i]);
                    if (Convert.ToHexStringLower(SHA256.HashData(small[..(count * 8)])) != entry.GetProperty("sha256").GetString()) Invalid(c.Name);
                }
                else if (dtype == "float32")
                {
                    if (count == 0)
                    {
                        emptyCount++;
                        Fields(binding, "empty_metadata", "logical_shape", "source_dtype");
                        if (profile == Rec || c.Name != EmptyRoi || !shape.SequenceEqual(new[] { 0 }) || binding.GetProperty("empty_metadata").GetString() != EmptyRoi) Invalid("Unexpected empty constant.");
                        var empty = empties.RootElement.GetProperty(EmptyRoi); Fields(empty, "dtype", "logical_shape");
                        if (empty.GetProperty("dtype").GetString() != "float32" || !Shape(empty.GetProperty("logical_shape")).SequenceEqual(shape) || entry.GetProperty("sha256").GetString() != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") Invalid("Empty ROI schema.");
                        continue;
                    }
                    Fields(binding, "tensor", "logical_shape", "source_dtype"); string name = binding.GetProperty("tensor").GetString()!;
                    var tensor = doc.Tensors.SingleOrDefault(t => t.Name == name) ?? throw new InvalidDataException("Missing tensor.");
                    int[] physical = shape.Length == 0 ? [1] : shape;
                    if (tensor.Type != 0 || tensor.ByteLength != (ulong)count * 4 || !tensor.Dimensions.SequenceEqual(physical.AsEnumerable().Reverse().Select(d => (ulong)d))) Invalid(c.Name);
                    slots.Add(tensor);
                    if (entry.TryGetProperty("values", out var values))
                    {
                        float[] expected = FloatValues(values); if (count > 32 || expected.Length != count) Invalid(c.Name);
                        context.ReadTensorBytes(tensor,0,small[..(count*4)],ct);
                        for (int i = 0; i < count; i++) if (BitConverter.SingleToInt32Bits(expected[i]) != BinaryPrimitives.ReadInt32LittleEndian(small.Slice(i * 4, 4))) Invalid(c.Name);
                        if (Convert.ToHexStringLower(SHA256.HashData(small[..(count * 4)])) != entry.GetProperty("sha256").GetString()) Invalid(c.Name);
                    }
                    else
                    {
                        AppendWeight(context, tensor, weightHash, weightBuffer, ct);
                        if (Convert.ToHexStringLower(weightHash.GetHashAndReset()) != entry.GetProperty("sha256").GetString())
                            Invalid($"Weight SHA256 mismatch for {c.Name}.");
                    }
                }
                else Invalid(c.Name);
            }
            if (integers.RootElement.EnumerateObject().Count() != integerCount || emptyCount != (profile == Rec ? 0 : 1) || empties.RootElement.EnumerateObject().Count() != emptyCount || slots.Count != (profile == Rec ? 196 : 202) || integerCount != (profile == Rec ? 12 : 0) || doc.Tensors.Count != slots.Count || !doc.HasCompleteTensorRanges) Invalid("constants/tensors");
            GgufValue? characters = null;
            if (profile == Rec)
            {
                if (!doc.Metadata.TryGetValue("maomi.ctc_characters", out characters)) Invalid("Missing CTC dictionary.");
                ValidateCharacters(characters!, ct);
            }
            FixedGraph graph = Compile(json, profile, ct);
            var layout = profile == Rec && context.Kernels.UsesFp32Fma ? ChannelsLastPlan.Inspect(graph, Squeeze.Packing) : default;
            return new(profile, json, slots.ToArray(), graph.Plan.PeakWorkspaceBytes, characters, layout);
        }
        catch (Exception e) when (e is JsonException or InvalidDataException or InvalidOperationException or KeyNotFoundException or FormatException or OverflowException or ArgumentException)
        { issues.Add(EngineError.InvalidModelSchema, "maomi.execution_plan/tensor_map", null, $"Frozen OCR schema mismatch: {e.Message}"); return null; }
    }
    internal static void ValidateCharacters(GgufValue characters, CancellationToken ct = default)
    {
        if (characters.Type != GgufValueType.Array || characters.ElementType != GgufValueType.String || characters.Items.Count != 6625) Invalid("CTC dictionary shape/type.");
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var utf8 = new UTF8Encoding(false, true); Span<byte> encoded = stackalloc byte[32];
        for (int i = 0; i < 6625; i++)
        {
            ct.ThrowIfCancellationRequested(); var entry = characters.Items[i];
            if (entry.Type != GgufValueType.String || entry.Value is not string text || text.Length is < 1 or > 5) Invalid("CTC dictionary entry.");
            string value = (string)entry.Value;
            int length = utf8.GetBytes(value, encoded[4..]);
            BinaryPrimitives.WriteInt32LittleEndian(encoded, length); hash.AppendData(encoded[..(4 + length)]);
        }
        // Canonical concatenation: each exact strict-UTF8 entry preceded by UInt32LE byte length.
        // Independently derived from frozen ctc-characters.json; includes literal blank and final space.
        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != "1ecc84b5a25d0c2f4e45cf88ba89da4e4ddf032d772ba1d8a72d989a4ba2867d") Invalid("CTC dictionary content SHA256.");
    }
    private static (string Hash, int Length, string Source) Pins(string profile) => profile switch
    {
        Rec => ("92b5910370c86e3bdc653488f27258019452206a2fa91e4a61ff0c7cc88c1c2c", 221453, "e0fc7a260267ff8c1ed9cd7f77410d3fcafee6bc10c132bfb8ba00451e6c06ec"),
        Det320 or Plan320 => ("f523b36a1e54d1150f7444fb221188def50cfc20849b7baa762340af82f304b3", 209711, "c4cae5448ebc968c16f7f372283b5fc28c32b1b4fdea1571e19943c613859d50"),
        Det640 or Plan640 => ("8f700c9b68cab834889b3b3a228d444925fb69b80bddf01e36fdca2727f30c5f", 209875, "d4a91e8989784267ac633d38a90dc4262334cbbe1111b6338897629e03c2eff1"),
        _ => throw new InvalidDataException("Unregistered profile.")
    };
    private static string? Text(GgufDocument d, string key) => d.Metadata.TryGetValue(key, out var value) && value.Type == GgufValueType.String ? (string)value.Value : null;
    private static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    private static FixedGraph Compile(string json, string profile, CancellationToken ct)
    {
        bool recognition = profile == Rec;
        int side = profile == Det320 ? 320 : 640;
        string planProfile = profile switch { Det320 => Plan320, Det640 => Plan640, _ => Rec };
        return PaddleGraphCompiler.Compile(json, planProfile, Pins(profile).Source, 12,
            "x", recognition ? [1, 3, 48, 320] : [1, 3, side, side],
            recognition ? "softmax_11.tmp_0" : "sigmoid_0.tmp_0",
            recognition ? [1, 40, 6625] : [1, 1, side, side], recognition ? 365 : 297, 600, ct);
    }
}
