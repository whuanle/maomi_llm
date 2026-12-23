using System.Buffers;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// Both packing paths consume graph-order FP32, regardless of the file's storage layout.
internal readonly ref struct GraphSlots(ModelLoadContext context, float[][]? folded)
{
    private readonly ModelLoadContext _context = context;
    public static implicit operator GraphSlots(ModelLoadContext context) => new(context, null);

    internal float Scalar(FixedValue value)
    {
        float result = 0;
        WithTensorBytes(value.TensorSlot, 0, sizeof(float), (bytes, _) => result = MemoryMarshal.Read<float>(bytes), 0);
        return result;
    }

    internal void WithTensorBytes<T>(int slot, long offset, int count, ReadOnlySpanAction<byte, T> action, T argument)
    {
        if (folded is null) _context.WithTensorBytes(slot, offset, count, action, argument);
        else action(MemoryMarshal.AsBytes(folded[slot].AsSpan()).Slice(checked((int)offset), count), argument);
    }
}

internal abstract class PaddleSource(string modelType, string graphHash)
{
    internal string ModelType => modelType;
    internal string GraphHash => graphHash;
    internal virtual IReadOnlyList<string> Aliases => Array.Empty<string>();
    internal abstract string Verify(ModelValidationContext context, CancellationToken ct);
    internal abstract void Bind(PaddleWeights weights);

    internal string ReadResource(string name)
    {
        using var stream = GetType().Assembly.GetManifestResourceStream(name) ?? throw new InvalidDataException(name);
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    }

    internal string[] ReadCharacters(PaddleCtcDefinition definition, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(ReadResource("characters.json"));
        var labels = doc.RootElement.EnumerateArray().Select(v => v.GetString()!).ToArray();
        FixedGraphPlanProfile.ValidateLabels(labels, definition, ct);
        return labels;
    }
}

internal sealed partial class FixedGraphPlanProfile
{
    private string? _sourceName;
    internal static FixedGraphPlanProfile? ValidateSource(ModelValidationContext context, PaddleCtcDefinition definition,
        PaddleSource source, CancellationToken ct)
    {
        var doc = context.Document;
        if (!BitConverter.IsLittleEndian || !doc.HasCompleteTensorRanges || doc.Tensors.Count is < 1 or > 1024 ||
            doc.KnownWeightBytes > 32UL << 20 || doc.Tensors.Any(t => t.Type is not (0 or 1)))
        {
            context.Diagnostics.Add(EngineError.InvalidModelSchema, "paddle.weights", null, "Unsupported recognition tensor layout.");
            return null;
        }
        // The whole-file pin covers the tensor names, shapes, precision, offsets and data.
        string name = source.Verify(context, ct);
        string json = source.ReadResource("graph.json");
        if (Hash(json) != source.GraphHash) throw new InvalidDataException("Recognition graph hash mismatch.");
        var graph = Compile(json, definition, ct);
        var layout = definition.SupportsChannelsLast && context.Kernels.UsesFp32Fma ? ChannelsLastPlan.Inspect(graph) : default;
        if (checked(graph.Plan.PeakWorkspaceBytes + layout.TraceBytes) > definition.MaxWorkspaceBytes)
            throw new InvalidDataException("Workspace exceeds family cap.");

        // Allow for the decoded source, folded graph, and packed kernels coexisting at load.
        ulong decoded = checked((ulong)doc.Tensors.Sum(t => (long)t.ElementCount) * sizeof(float));
        ulong folded = checked((ulong)graph.Values.Where(v => v.TensorSlot >= 0).Sum(v => (long)v.Elements) * sizeof(float));
        return new(definition, json, doc.Tensors.ToArray(), graph.Plan.PeakWorkspaceBytes, null,
            checked(decoded + folded + CtcProjection.Reservation(graph)), CtcProjection.WorkspaceBytes(graph), layout)
            { _sourceName = name };
    }
}
