using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

internal sealed class RecognitionPlan : IFp32RecognitionPlan
{
    public void Validate(GgufDocument document)
    {
        // The original rec export may omit the version. Empty constants belong to the detector.
        var metadata = document.Metadata;
        if (metadata.TryGetValue("maomi.schema_version", out var version) &&
            (version.Type != GgufValueType.UInt32 || (uint)version.Value != 1))
            throw new InvalidDataException("Expected PP-OCRv4 recognition schema version 1.");
        if (metadata.ContainsKey("maomi.empty_constants") ||
            !metadata.TryGetValue("maomi.integer_constants", out var integers) ||
            integers.Value is not string { Length: <= 4096 })
            throw new InvalidDataException("Unexpected PP-OCRv4 recognition constants.");
    }

    public ICtcClassifier PackClassifier(ReadOnlySpan<float> weights, float[] bias, CancellationToken ct)
        => new Classifier(weights, bias, ct);

    private static ChannelsLastPlan.DepthKernel? PackDepth(int channels, int width, int size, int strideX,
        ReadOnlySpan<float> weights, float[] bias)
    {
        if (channels is not (240 or 480) || width != 80 || size != 5 || strideX != 1) return null;
        return new DepthFive(channels, weights, bias).Run;
    }

    // Inspect is called only for FP32 FMA. Gate storage is charged to the model
    // before any of its 16-output double-precision panels are allocated.
    public ChannelsLastPlan.Layout Inspect(FixedGraph graph)
    {
        var layout = ChannelsLastPlan.Inspect(graph, Squeeze.Packing);
        // The new layer descriptors and delegates replace existing weight panels.
        // Reserve 8 KiB for direct activations and delegates, 4 KiB for the 20 prefix stages,
        // and 2 KiB for the additional pointwise delegate slots.
        return layout.End == 0 ? layout : layout with { ConstantBytes = checked(layout.ConstantBytes + 14 * 1024) };
    }

    public ChannelsLastPlan? Prepare(FixedGraph graph, ChannelsLastPlan.Layout layout, GraphSlots slots, CancellationToken ct)
    {
        if (CtcProjection.Reservation(graph) != 256UL + sizeof(float) * (120UL + 1) * 6625)
            throw new InvalidDataException("Unexpected PP-OCRv4 CTC projection.");

        // Merge only bit-identical adjacent pixels with a dead input buffer.
        // The fused affine hard-swish preserves the seven original FP32 operations.
        // For nodes 9 and 57 the original convolution and final activation overlap.
        // The final activation is disjoint from the convolution input. Write there
        // directly, activate in place, then expand identical pixels backwards.
        var region = layout.End > 0 ? new ChannelsLastPlan(graph, layout, slots, ct,
            compactMinimumChannels: 16, compactMaximumPixels: 4096,
            pool: FinalPool.Run, directPoints: [9, 57], packDepth: PackDepth,
            packPoint: static (node, inputs, weights, bias) => node == 197 && inputs == 480
                ? new GatedPoint(weights, bias).Run : null) : null;
        ClippedSwish.Prepare(graph, slots, ct);
        if (region is null) graph.PreparePointwise(ct);
        else
        {
            StripePlan.Attach(graph, region, slots, ct);
            graph.Nodes[238].Convolution = Sequence.Run;
            graph.Nodes[353].Convolution = Sequence.Run;
        }
        return region;
    }
}
