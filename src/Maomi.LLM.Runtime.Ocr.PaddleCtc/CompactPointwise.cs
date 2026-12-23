using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>Collapse adjacent identical HWC pixels in the last use of a Paddle CTC activation.
/// Padding becomes a repeated vector even after bias, gating and depthwise convolution.
/// Compare all bits, including sign bits of zero. No approximation or padding assumption.</summary>
internal static class CompactPointwise
{
    internal static void Run(CpuKernelDispatch cpu, PackedConvolution? kernel, Span<float> input,
        ReadOnlySpan<float> bias, Span<float> output, int channels, CancellationToken ct,
        ClippedSwish? swish = null, Span<float> result = default, ChannelsLastPlan.PoolKernel? point = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        int pixels = input.Length / channels;
        if (pixels is < 1 or > 4096 || input.Length != pixels * channels ||
            output.Length != pixels * bias.Length || input.Overlaps(output))
            throw new ArgumentException("Unexpected pointwise geometry.");
        ct.ThrowIfCancellationRequested();
        Span<ushort> sources = stackalloc ushort[pixels];
        int kept = Compact(input, channels, sources, ct);
        int stride = bias.Length;
        // The packed kernel handles six pixels at a time. A few extra rows
        // of already initialized input avoid its scalar tail. Discard those outputs.
        int count = swish == null && point == null ? kept : (kept + 5) / 6 * 6;
        if (count > pixels) count = kept;
        if (point != null)
            point(input[..(count * channels)], output[..(count * stride)], ct);
        else
            kernel!.Run(cpu, input[..(count * channels)], bias, output[..(count * stride)], 1, count, 1, 1, false, ct);
        if (swish != null)
        {
            if (result.Length != output.Length) throw new ArgumentException("Unexpected activation extent.");
            swish.Run(output[..(kept * stride)], result[..(kept * stride)], ct);
            output = result;
        }
        if (kept == pixels) return;

        // The source index never exceeds the destination. Walking backwards
        // preserves every compact result until its final reader has consumed it.
        for (int i = pixels - 1; i > sources[i]; i--)
        {
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            output.Slice(sources[i] * stride, stride).CopyTo(output[(i * stride)..]);
        }
        ct.ThrowIfCancellationRequested();
    }

    private static int Compact(Span<float> x, int stride, Span<ushort> sources, CancellationToken ct)
    {
        var bits = MemoryMarshal.Cast<float, int>(x);
        int kept = 1;
        sources[0] = 0;
        for (int i = 1; i < sources.Length; i++)
        {
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            int at = i * stride, prior = (kept - 1) * stride;
            if (bits[at] != bits[prior] ||
                !bits.Slice(at, stride).SequenceEqual(bits.Slice(prior, stride)))
            {
                if (kept != i) bits.Slice(at, stride).CopyTo(bits[(kept * stride)..]);
                kept++;
            }
            sources[i] = (ushort)(kept - 1);
        }
        return kept;
    }
}
