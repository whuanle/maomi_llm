using Maomi.LLM.Runtime.Extensibility;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Memory;
using static Maomi.LLM.Runtime.Models.Ocr.PaddleCtc.PaddleGraphCompiler;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal enum FixedOp { Erf, Conv, Add, Clip, Mul, Div, GlobalAveragePool, Relu, HardSigmoid, AveragePool, Sigmoid, Reshape, Transpose, ReduceMean, Sub, Pow, Sqrt, Gemm, Slice, Squeeze, MatMul, Softmax, Concat, Resize, ConvTranspose }
internal sealed record FixedValue(string Name, int[] Shape, int TensorSlot, long[]? Integers, bool Empty = false)
{
    internal int Elements => TensorTransformKernels.Count(Shape);
    internal bool Constant => Empty || TensorSlot >= 0 || Integers is not null;
}
internal sealed class FixedNode
{
    internal required string Name { get; init; }
    internal required FixedOp Op { get; init; }
    internal required int[] Inputs { get; init; }
    internal required int Output { get; init; }
    internal delegate void ConvKernel(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, CancellationToken ct);
    internal ConvKernel? Convolution { get; set; }
    internal ClippedSwish? Activation { get; set; }
    internal int StemScratchOffset { get; set; } = -1;
    internal int PointwiseScratchOffset { get; set; } = -1;
    internal int[] Strides { get; init; } = [];
    internal int[] Pads { get; init; } = [];
    internal int[] Dilations { get; init; } = [];
    internal int[] Kernel { get; init; } = [];
    internal int[] Axes { get; init; } = [];
    internal int[] SliceOffsets { get; init; } = [];
    internal long[] SliceSteps { get; init; } = [];
    internal int Axis { get; init; }
    internal int Groups { get; init; } = 1;
    internal float Alpha { get; init; } = 1;
    internal float Beta { get; init; } = 1;
    internal bool TransA { get; init; }
    internal bool TransB { get; init; }
}
internal sealed class FixedGraph
{
    // Native source weights are folded once after admission. Legacy GGUF reads its mapped slots.
    internal float[][]? Folded { get; set; }
    internal required FixedValue[] Values { get; init; }
    internal required FixedNode[] Nodes { get; init; }
    internal required TensorGraph Graph { get; init; }
    internal required bool[] FuseHardSwish { get; init; }
    internal ExecutionPlan Plan => Graph.Plan;
    internal IReadOnlyList<int> Offsets => Graph.Offsets;
    internal int FinalValue => Graph.Output;

    internal void PreparePointwise(CancellationToken ct)
    {
        for (int i = 0; i < Nodes.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            var node = Nodes[i];
            bool stem = Folded != null && StrideTwoStem.Matches(this, node);
            if (!stem && node is not { Op: FixedOp.Conv, Groups: 1, Strides: [1, 1],
                Pads: [0, 0, 0, 0], Dilations: [1, 1] }) continue;
            if (!stem && (Values[node.Inputs[0]].Shape is not [1, int inputs, int h, int w] ||
                Values[node.Inputs[1]].Shape is not [int outputs, int channels, 1, 1] ||
                inputs != channels || !Values[node.Output].Shape.AsSpan().SequenceEqual([1, outputs, h, w])))
                continue;

            // Lifetimes are inclusive. Keep all live buffers (including unrelated
            // residual paths and views) intact, even when a prefix uses a shorter arena.
            int end = 0;
            foreach (var buffer in Plan.Buffers)
                if (buffer.Lifetime.FirstOperation <= i && i <= buffer.Lifetime.LastOperation)
                    end = Math.Max(end, checked(buffer.Offset + buffer.Lifetime.ByteLength));
            if (stem)
            {
                // The stem input can occupy the end of the shortened CTC arena.
                // Try the gap immediately after the output, checking every live alias.
                int gap = checked(Offsets[node.Output] + Values[node.Output].Elements * sizeof(float));
                bool occupied = Plan.Buffers.Any(b => b.Lifetime.FirstOperation <= i && i <= b.Lifetime.LastOperation &&
                    b.Offset < gap + StrideTwoStem.Bytes && b.Offset + b.Lifetime.ByteLength > gap);
                node.StemScratchOffset = occupied ? end : gap;
            }
            else node.PointwiseScratchOffset = end;
        }
    }
}

// The SHA guard is the registration boundary: there is no arbitrary graph registration.
// Parsing/compilation during Inspect is temporary. Load rebuilds the accounted immutable
// nodes after the model reservation has been resized to resident bytes.
internal sealed partial class FixedGraphPlanProfile : ValidatedModelProfile
{
    private readonly PaddleCtcDefinition _definition;
    internal PaddleCtcDefinition Definition => _definition;
    private readonly string _json;
    private readonly GgufValue? _characters;
    internal const int RecognitionScratchBytes = 48 * 320 * 3;
    private readonly ChannelsLastPlan.Layout _layout;
    internal int WorkspaceCapacity { get; }
    internal int TraceCapacity => checked(WorkspaceCapacity + _layout.TraceBytes);
    internal int FastWorkspaceCapacity { get; }
    private FixedGraphPlanProfile(PaddleCtcDefinition definition, string json, GgufTensorInfo[] tensors,
        int workspace, GgufValue? characters, ulong packBytes, int fastWorkspace, ChannelsLastPlan.Layout layout) : base(tensors, checked(8UL * 1024 * 1024 + (ulong)definition.Classes * 64 + packBytes + layout.ConstantBytes),
            checked((ulong)workspace + (ulong)layout.TraceBytes + RecognitionScratchBytes + 4096 + 256 + 63))
    { _definition = definition; _json = json; _characters = characters; WorkspaceCapacity = workspace; FastWorkspaceCapacity = fastWorkspace; _layout = layout; }
    public override string? ProfileName => _sourceName ?? _definition.Profile;
    internal FixedGraphConstants BuildConstants(ModelLoadContext context, CancellationToken ct, IFp32RecognitionPlan? fp32Plan = null)
    {
        var graph = Compile(_json, _definition, ct);
        if (graph.Plan.PeakWorkspaceBytes != WorkspaceCapacity) throw new InvalidDataException("Workspace drift.");
        string[] characters;
        if (_characters is null)
        {
            var source = _definition.Source!;
            characters = source.ReadCharacters(_definition, ct);
            var weights = new PaddleWeights(graph, Tensors, context, ct);
            source.Bind(weights);
            graph.Folded = weights.Finish();
        }
        else
        {
            characters = new string[_definition.Classes];
            for (int i = 0; i < characters.Length; i++) { ct.ThrowIfCancellationRequested(); characters[i] = (string)_characters.Items[i].Value; }
        }
        var slots = new GraphSlots(context, graph.Folded);
        var region = fp32Plan is not null
            ? fp32Plan.Prepare(graph, _layout, slots, ct)
            : _layout.End > 0 ? new ChannelsLastPlan(graph, _layout, slots, ct, _definition.CompactMinimumChannels) : null;
        if (region is null && graph.Folded != null) graph.PreparePointwise(ct);
        return new(graph, characters, CtcProjection.Create(graph, slots, ct, _layout.End > 0 ? fp32Plan : null), region);
    }
    internal static FixedGraphPlanProfile? Validate(ModelValidationContext context, PaddleCtcDefinition definition, CancellationToken ct,
        IFp32RecognitionPlan? fp32Plan = null)
    {
        var doc = context.Document;
        try
        {
            ct.ThrowIfCancellationRequested();
            if (Text(doc, "maomi.profile") != definition.Profile || Text(doc, "general.architecture") != definition.Architecture)
            { context.Diagnostics.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "Only explicitly pinned family profiles are accepted."); return null; }
            if (!BitConverter.IsLittleEndian) Invalid("Little endian required.");
            fp32Plan?.Validate(doc);
            string json = Text(doc, "maomi.execution_plan") ?? throw new InvalidDataException("Missing plan.");
            if (json.Length > 1048576 || Encoding.UTF8.GetByteCount(json) != definition.PlanBytes || Hash(json) != definition.PlanSha256 || Text(doc, "maomi.execution_plan_sha256") != definition.PlanSha256) Invalid("Plan hash/length.");
            if (Text(doc, "maomi.source_sha256") != definition.StaticSha256) Invalid("Static source.");
            string map = Text(doc, "maomi.tensor_map") ?? throw new InvalidDataException("Missing map.");
            if (map.Length > 262144 || Hash(map) != definition.MapSha256) Invalid("Tensor map.");
            string integers = Text(doc, "maomi.integer_constants") ?? throw new InvalidDataException("Missing integers.");
            if (integers.Length > 65536) Invalid("Integer metadata length.");
            using var plan = Parse(json); using var bindings = Parse(map); using var integerDoc = Parse(integers);
            var constants = plan.RootElement.GetProperty("constants");
            if (bindings.RootElement.EnumerateObject().Count() != constants.EnumerateObject().Count()) Invalid("Constant bindings.");
            List<GgufTensorInfo> slots = []; HashSet<string> tensorNames = new(StringComparer.Ordinal); int integerCount = 0;
            byte[] chunk = new byte[65536];
            foreach (var constant in constants.EnumerateObject())
            {
                ct.ThrowIfCancellationRequested(); var entry = constant.Value; var binding = bindings.RootElement.GetProperty(constant.Name);
                Fields(entry, "dtype", "shape", "sha256", "values");
                int[] shape = Shape(entry.GetProperty("shape")); int count = TensorTransformKernels.Count(shape);
                string dtype = entry.GetProperty("dtype").GetString()!;
                if (binding.GetProperty("source_dtype").GetString() != dtype || !Shape(binding.GetProperty("logical_shape")).SequenceEqual(shape)) Invalid("Binding shape/dtype.");
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                if (dtype == "int64")
                {
                    integerCount++; Fields(binding, "integer_metadata", "logical_shape", "source_dtype");
                    if (binding.GetProperty("integer_metadata").GetString() != constant.Name || count > 16) Invalid("Integer binding.");
                    var value = integerDoc.RootElement.GetProperty(constant.Name); Fields(value, "dtype", "logical_shape", "values");
                    var expected = LongValues(entry.GetProperty("values")); var actual = LongValues(value.GetProperty("values"));
                    if (value.GetProperty("dtype").GetString() != dtype || !Shape(value.GetProperty("logical_shape")).SequenceEqual(shape) || expected.Length != count || !expected.SequenceEqual(actual)) Invalid("Integer value.");
                    for (int i = 0; i < count; i++) BinaryPrimitives.WriteInt64LittleEndian(chunk.AsSpan(i * 8, 8), actual[i]);
                    hash.AppendData(chunk.AsSpan(0, count * 8));
                }
                else if (dtype == "float32")
                {
                    Fields(binding, "tensor", "logical_shape", "source_dtype"); string name = binding.GetProperty("tensor").GetString()!;
                    var tensor = doc.Tensors.SingleOrDefault(t => t.Name == name) ?? throw new InvalidDataException("Missing tensor.");
                    if (!tensorNames.Add(name) || count <= 0 || tensor.Type != 0 || tensor.ByteLength != checked((ulong)count * 4) || !tensor.Dimensions.SequenceEqual((shape.Length == 0 ? new[] { 1 } : shape).AsEnumerable().Reverse().Select(v => (ulong)v))) Invalid("Float binding.");
                    AppendWeight(context, tensor, hash, chunk, ct);
                    slots.Add(tensor);
                }
                else Invalid("Constant dtype.");
                if (Convert.ToHexStringLower(hash.GetHashAndReset()) != entry.GetProperty("sha256").GetString()) Invalid("Constant content SHA256.");
            }
            if (doc.Tensors.Count != slots.Count || slots.Count != definition.TensorCount || !doc.HasCompleteTensorRanges || integerDoc.RootElement.EnumerateObject().Count() != integerCount) Invalid("Tensor/integer inventory.");
            if (!doc.Metadata.TryGetValue("maomi.ctc_characters", out var characters)) Invalid("Missing dictionary.");
            ValidateCharacters(characters!, definition, ct);
            var graph = Compile(json, definition, ct);
            var layout = definition.SupportsChannelsLast && context.Kernels.UsesFp32Fma
                ? fp32Plan?.Inspect(graph) ?? ChannelsLastPlan.Inspect(graph) : default;
            if (checked(graph.Plan.PeakWorkspaceBytes + layout.TraceBytes) > definition.MaxWorkspaceBytes) Invalid("Workspace exceeds family cap.");
            return new(definition, json, slots.ToArray(), graph.Plan.PeakWorkspaceBytes, characters!, CtcProjection.Reservation(graph), CtcProjection.WorkspaceBytes(graph, layout.End > 0 && fp32Plan != null), layout);
        }
        catch (Exception error) when (error is JsonException or InvalidDataException or InvalidOperationException or KeyNotFoundException or FormatException or OverflowException or ArgumentException)
        { context.Diagnostics.Add(EngineError.InvalidModelSchema, "maomi.paddle_ctc", null, $"Pinned profile mismatch: {error.Message}"); return null; }
    }
    internal static void ValidateCharacters(GgufValue characters, PaddleCtcDefinition definition, CancellationToken ct = default)
    {
        if (characters.Type != GgufValueType.Array || characters.ElementType != GgufValueType.String || characters.Items.Count != definition.Classes) Invalid("CTC dictionary shape/type.");
        var labels = new string[definition.Classes];
        for (int i = 0; i < labels.Length; i++)
        {
            var entry = characters.Items[i];
            if (entry.Type != GgufValueType.String) Invalid("CTC dictionary entry.");
            labels[i] = (string)entry.Value;
        }
        ValidateLabels(labels, definition, ct);
    }
    internal static void ValidateLabels(string[] labels, PaddleCtcDefinition definition, CancellationToken ct)
    {
        if (labels.Length != definition.Classes) Invalid("CTC dictionary length.");
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var utf8 = new UTF8Encoding(false, true); Span<byte> encoded = stackalloc byte[32];
        foreach (string value in labels)
        {
            ct.ThrowIfCancellationRequested();
            if (value is null || value.Length is < 1 or > 5) Invalid("CTC dictionary entry.");
            int length = utf8.GetBytes(value, encoded[4..]);
            BinaryPrimitives.WriteInt32LittleEndian(encoded, length); hash.AppendData(encoded[..(4 + length)]);
        }
        // Canonical concatenation: each exact strict-UTF8 entry preceded by UInt32LE byte length.
        // Independently derived from frozen ctc-characters.json; includes literal blank and final space.
        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != definition.DictionarySha256) Invalid("CTC dictionary content SHA256.");
    }
    private static string? Text(GgufDocument d, string key) => d.Metadata.TryGetValue(key, out var value) && value.Type == GgufValueType.String ? (string)value.Value : null;
    private static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    private static FixedGraph Compile(string json, PaddleCtcDefinition definition, CancellationToken ct)
        => PaddleGraphCompiler.Compile(json, definition.Profile, definition.StaticSha256, definition.Opset,
            definition.InputName, [1, 3, 48, 320], definition.OutputName, [1, 40, definition.Classes],
            definition.NodeCount, 4096, ct);
}

internal static class PaddleGraphCompiler
{
    internal static void AppendWeight(ModelValidationContext context, GgufTensorInfo tensor, IncrementalHash hash,
        Span<byte> buffer, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfZero(buffer.Length);
        long length = checked((long)tensor.ByteLength!.Value);
        for (long offset = 0; offset < length;)
        {
            Span<byte> block = buffer[..(int)Math.Min(buffer.Length, length - offset)];
            context.ReadTensorBytes(tensor, offset, block, cancellationToken);
            hash.AppendData(block);
            offset += block.Length;
        }
    }

    internal static JsonDocument Parse(string text) => JsonDocument.Parse(text, new JsonDocumentOptions { MaxDepth = 16, AllowTrailingCommas = false, CommentHandling = JsonCommentHandling.Disallow });
    internal static void Invalid(string name) => throw new InvalidDataException(name);
    internal static void Fields(JsonElement e, params string[] allowed)
    { if (e.ValueKind != JsonValueKind.Object) Invalid("Expected object."); HashSet<string> seen = new(StringComparer.Ordinal); foreach (var field in e.EnumerateObject()) if (!allowed.Contains(field.Name, StringComparer.Ordinal) || !seen.Add(field.Name)) Invalid($"Unknown/duplicate field {field.Name}"); }
    internal static int[] Shape(JsonElement e) { int[] s = e.EnumerateArray().Select(v => v.GetInt32()).ToArray(); if (s.Any(d => d > 1000000) || TensorTransformKernels.Count(s) > 32 * 1024 * 1024) Invalid("Shape bound."); return s; }
    internal static long[] LongValues(JsonElement e) { List<long> values = []; FlattenLong(e, values); return values.ToArray(); }
    private static void FlattenLong(JsonElement e, List<long> output) { if (e.ValueKind == JsonValueKind.Array) { foreach (var v in e.EnumerateArray()) FlattenLong(v, output); } else { if (output.Count >= 16) Invalid("Integer bound."); output.Add(e.GetInt64()); } }
    internal static float[] FloatValues(JsonElement e) { List<float> values = []; FlattenFloat(e, values); return values.ToArray(); }
    private static void FlattenFloat(JsonElement e, List<float> output) { if (e.ValueKind == JsonValueKind.Array) { foreach (var v in e.EnumerateArray()) FlattenFloat(v, output); } else { if (output.Count >= 32) Invalid("Scalar bound."); float f = e.GetSingle(); if (!float.IsFinite(f)) Invalid("Nonfinite constant."); output.Add(f); } }

    internal static FixedGraph Compile(string json, string profile, string staticSha256, int opsetVersion,
        string inputName, int[] expectedInput, string final, int[] finalShape, int nodeCount, int maxValues, CancellationToken ct)
    {
        using var document = Parse(json); var root = document.RootElement;
        Fields(root, "profile", "source_sha256", "static_sha256", "source_revision", "input_shape", "output", "opset", "dimensions", "operators", "constants", "nodes");
        if (root.GetProperty("profile").GetString() != profile || root.GetProperty("static_sha256").GetString() != staticSha256) Invalid("Plan static source.");
        var opset = root.GetProperty("opset"); if (opset.GetArrayLength() != 1 || opset[0].GetProperty("domain").GetString() != "" || opset[0].GetProperty("version").GetInt32() != opsetVersion) Invalid("opset");
        List<FixedValue> values = [new(inputName, Shape(root.GetProperty("input_shape")), -1, null)]; Dictionary<string, int> names = new(StringComparer.Ordinal) { [inputName] = 0 };
        if (!values[0].Shape.SequenceEqual(expectedInput)) Invalid("input_shape");
        int slot = 0;
        foreach (var c in root.GetProperty("constants").EnumerateObject())
        { bool integer = c.Value.GetProperty("dtype").GetString() == "int64"; int[] shape = Shape(c.Value.GetProperty("shape")); bool empty = TensorTransformKernels.Count(shape) == 0;
            if (!names.TryAdd(c.Name, values.Count)) Invalid("Duplicate constant."); values.Add(new(c.Name, shape, integer || empty ? -1 : slot++, integer ? LongValues(c.Value.GetProperty("values")) : null, empty)); }
        List<FixedNode> nodes = []; HashSet<string> nodeNames = new(StringComparer.Ordinal);
        foreach (var n in root.GetProperty("nodes").EnumerateArray())
        {
            ct.ThrowIfCancellationRequested(); if (nodes.Count >= nodeCount) Invalid("Node cap."); Fields(n, "index", "name", "op", "inputs", "outputs", "output_shapes", "attrs");
            string name = n.GetProperty("name").GetString()!; if (n.GetProperty("index").GetInt32() != nodes.Count || !nodeNames.Add(name)) Invalid("Node order/name.");
            FixedOp op = n.GetProperty("op").GetString() switch { "Erf" => FixedOp.Erf, "Conv" => FixedOp.Conv, "Add" => FixedOp.Add, "Clip" => FixedOp.Clip, "Mul" => FixedOp.Mul, "Div" => FixedOp.Div, "GlobalAveragePool" => FixedOp.GlobalAveragePool, "Relu" => FixedOp.Relu, "HardSigmoid" => FixedOp.HardSigmoid, "AveragePool" => FixedOp.AveragePool, "Sigmoid" => FixedOp.Sigmoid, "Reshape" => FixedOp.Reshape, "Transpose" => FixedOp.Transpose, "ReduceMean" => FixedOp.ReduceMean, "Sub" => FixedOp.Sub, "Pow" => FixedOp.Pow, "Sqrt" => FixedOp.Sqrt, "Gemm" => FixedOp.Gemm, "Slice" => FixedOp.Slice, "Squeeze" => FixedOp.Squeeze, "MatMul" => FixedOp.MatMul, "Softmax" => FixedOp.Softmax, "Concat" => FixedOp.Concat, "Resize" => FixedOp.Resize, "ConvTranspose" => FixedOp.ConvTranspose, _ => throw new InvalidDataException("Unknown operator.") };
            int[] inputs = n.GetProperty("inputs").EnumerateArray().Select(v => names.TryGetValue(v.GetString()!, out int id) ? id : throw new InvalidDataException("Missing/out-of-order input.")).ToArray();
            if (inputs.Length is < 1 or > 5 || n.GetProperty("outputs").GetArrayLength() != 1 || n.GetProperty("output_shapes").GetArrayLength() != 1) Invalid("Node arity.");
            string output = n.GetProperty("outputs")[0].GetString()!; int[] shape = Shape(n.GetProperty("output_shapes")[0]);
            if (!shape.SequenceEqual(Shape(root.GetProperty("dimensions").GetProperty(output))) || !names.TryAdd(output, values.Count)) Invalid("Output dimensions/unique value.");
            bool validArity = op switch
            {
                FixedOp.Conv or FixedOp.ConvTranspose => inputs.Length is 2 or 3,
                FixedOp.Gemm or FixedOp.Clip or FixedOp.Resize => inputs.Length == 3,
                FixedOp.Add or FixedOp.Sub or FixedOp.Mul or FixedOp.Div or FixedOp.Pow or
                    FixedOp.MatMul or FixedOp.Reshape => inputs.Length == 2,
                FixedOp.Concat => true,
                FixedOp.Slice => inputs.Length is 4 or 5,
                _ => inputs.Length == 1
            };
            if (!validArity) Invalid("Unexpected operand count.");
            var a = n.GetProperty("attrs");
            string[] allowed = op switch { FixedOp.Conv or FixedOp.ConvTranspose => ["dilations", "kernel_shape", "strides", "group", "pads"], FixedOp.AveragePool => ["kernel_shape", "strides", "pads", "ceil_mode", "count_include_pad"], FixedOp.HardSigmoid => ["alpha", "beta"], FixedOp.Transpose => ["perm"], FixedOp.ReduceMean or FixedOp.Squeeze => ["axes"], FixedOp.Gemm => ["alpha", "beta", "transA", "transB"], FixedOp.Concat or FixedOp.Softmax => ["axis"], FixedOp.Resize => ["mode", "coordinate_transformation_mode", "nearest_mode"], _ => [] }; Fields(a, allowed);
            int[] ints(string key) => a.TryGetProperty(key, out var value) ? value.EnumerateArray().Select(v => v.GetInt32()).ToArray() : [];
            int integer(string key, int fallback) => a.TryGetProperty(key, out var value) ? value.GetInt32() : fallback;
            float number(string key, float fallback) => a.TryGetProperty(key, out var value) ? value.GetSingle() : fallback;
            int[] sliceOffsets = [], computed = new int[shape.Length]; long[] sliceSteps = [];
            if (op == FixedOp.Slice)
            {
                if (inputs.Length is not (4 or 5)) Invalid("Slice arity."); sliceOffsets = new int[shape.Length]; sliceSteps = new long[shape.Length];
                long[] starts = values[inputs[1]].Integers!, ends = values[inputs[2]].Integers!, axes = values[inputs[3]].Integers!;
                long[] steps = inputs.Length == 5 ? values[inputs[4]].Integers! : Enumerable.Repeat(1L, starts.Length).ToArray();
                TensorTransformKernels.SliceParameters(values[inputs[0]].Shape, starts, ends, axes, steps, sliceOffsets, sliceSteps, computed); if (!shape.SequenceEqual(computed)) Invalid("Slice shape.");
            }
            if (op == FixedOp.Reshape) { if (inputs.Length != 2 || values[inputs[1]].Integers is null) Invalid("Reshape shape constant."); TensorTransformKernels.ReshapeShape(values[inputs[0]].Shape, values[inputs[1]].Integers, computed); if (!shape.SequenceEqual(computed)) Invalid("Reshape output."); }
            if (op == FixedOp.Squeeze) { TensorTransformKernels.SqueezeShape(values[inputs[0]].Shape, ints("axes"), computed); if (!shape.SequenceEqual(computed)) Invalid("Squeeze output."); }
            if (op == FixedOp.Resize && (inputs.Length != 3 || values[inputs[1]].Elements != 0 || a.GetProperty("mode").GetString() != "nearest" || a.GetProperty("coordinate_transformation_mode").GetString() != "asymmetric" || a.GetProperty("nearest_mode").GetString() != "floor")) Invalid("Resize policy.");
            if (op == FixedOp.AveragePool && (integer("ceil_mode", 0) != 0 || integer("count_include_pad", 0) != 0)) Invalid("Pool policy.");
            var node = new FixedNode { Name = name, Op = op, Inputs = inputs, Output = values.Count, Strides = ints("strides"), Pads = ints("pads"), Dilations = ints("dilations"), Kernel = ints("kernel_shape"), Axes = op == FixedOp.Transpose ? ints("perm") : ints("axes"), SliceOffsets = sliceOffsets, SliceSteps = sliceSteps, Axis = integer("axis", 1), Groups = integer("group", 1), Alpha = number("alpha", op == FixedOp.HardSigmoid ? .2f : 1), Beta = number("beta", op == FixedOp.HardSigmoid ? .5f : 1), TransA = integer("transA", 0) == 1, TransB = integer("transB", 0) == 1 };
            nodes.Add(node); values.Add(new(output, shape, -1, null));
        }
        if (nodes.Count != nodeCount || values.Count > maxValues) Invalid("Frozen graph size.");
        if (root.GetProperty("output").GetArrayLength() != 1 || root.GetProperty("output")[0].GetString() != final || values[^1].Name != final) Invalid("Final output.");
        if (!values[^1].Shape.SequenceEqual(finalShape)) Invalid("Final shape.");
        var tensors = values.Select((v, i) => new GraphTensor(v.Name, v.Shape,
            i == 0 ? TensorSource.Input : v.Constant ? TensorSource.Constant : TensorSource.Intermediate)).ToArray();
        var operations = nodes.Select(n => new GraphStep(n.Name, n.Op.ToString(), n.Inputs, n.Output,
            (n.Op is FixedOp.Reshape or FixedOp.Squeeze) && !values[n.Inputs[0]].Constant)).ToArray();
        var graph = TensorGraph.Compile(tensors, operations, values.Count - 1, ct);
        bool[] hardSwish = new bool[nodes.Count];
        for (int i = 0; i + 1 < nodes.Count; i++)
        {
            var gate = nodes[i];
            var product = nodes[i + 1];
            if (gate.Op != FixedOp.HardSigmoid || gate.Inputs.Length != 1 || product.Op != FixedOp.Mul ||
                product.Inputs.Length != 2 || graph.Consumers[gate.Output] != 1) continue;
            int x = gate.Inputs[0];
            hardSwish[i] = !values[x].Constant &&
                ((product.Inputs[0] == x && product.Inputs[1] == gate.Output) ||
                 (product.Inputs[1] == x && product.Inputs[0] == gate.Output)) &&
                values[x].Shape.SequenceEqual(values[gate.Output].Shape) &&
                values[x].Shape.SequenceEqual(values[product.Output].Shape);
        }
        return new() { Values = values.ToArray(), Nodes = nodes.ToArray(), Graph = graph, FuseHardSwish = hardSwish };
    }
}
internal sealed class FixedGraphConstants(FixedGraph graph, string[]? characters = null, CtcProjection? projection = null, ChannelsLastPlan? region = null) : LoadedModelConstants
{
    internal ChannelsLastPlan? Region { get; private set; } = region;
    private FixedGraph? _graph = graph;
    internal CtcProjection? Projection { get; private set; } = projection;
    private IReadOnlyList<string>? _characters = characters is null ? null : Array.AsReadOnly(characters);
    internal FixedGraph Graph => _graph ?? throw new ObjectDisposedException(nameof(FixedGraphConstants));
    internal IReadOnlyList<string> Characters => _characters ?? throw new ObjectDisposedException(nameof(FixedGraphConstants));
    public override void Dispose() { _graph = null; _characters = null; Projection = null; Region = null; }
}
