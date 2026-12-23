using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

/// <summary>Keep an exact horizontal run compact across the local convolution stack.
/// Global pooling needs the real multiplicity of each pixel, so restore it first.</summary>
internal sealed class StripePlan
{
    private const int Last = 160;
    private const int Plane = 24 * 160 * 64;
    private readonly int _source, _target;
    private readonly record struct Stage(ChannelsLastPlan.Layer Layer, ClippedSwish Activation,
        int Radius, int StrideY, int StrideX);
    private readonly Stage[] _stages = new Stage[Last / 8];

    internal static void Attach(FixedGraph g, ChannelsLastPlan region, GraphSlots slots, CancellationToken ct)
    {
        var plan = new StripePlan(g, region, slots, ct);
        region.SetPrefix(Last, plan.Run);
    }

    private StripePlan(FixedGraph g, ChannelsLastPlan region, GraphSlots slots, CancellationToken ct)
    {
        // The pinned graph is a single chain of Conv + seven-step hard swish.
        // No branch or still-live activation may share the two scratch planes.
        _source = g.Nodes[0].Output;
        if (g.Graph.Consumers[0] != 1 || g.Values[_source].Shape is not [1, 16, 24, 160])
            throw new InvalidDataException("Expected a single v4 stem.");
        int previous = _source;
        for (int i = 1; i < Last; i += 8)
        {
            ct.ThrowIfCancellationRequested();
            var node = g.Nodes[i];
            if (node.Inputs[0] != previous || g.Graph.Consumers[previous] != 1 ||
                g.Graph.Consumers[node.Output] != 1 || g.Nodes[i + 1].Inputs[0] != node.Output ||
                g.Values[node.Output].Elements > Plane)
                throw new InvalidDataException("Unexpected v4 backbone chain.");
            var activation = g.Nodes[i + 1].Activation ?? ClippedSwish.Create(g, i + 1, slots, true)
                ?? throw new InvalidDataException("Unexpected v4 activation.");
            _stages[i / 8] = new(region.GetLayer(i), activation, g.Values[node.Inputs[1]].Shape[2] / 2,
                node.Strides[0], node.Strides[1]);
            previous = g.Nodes[i + 7].Output;
        }
        _target = previous;
    }

    // Find a suffix of identical 16-channel pixels common to all rows. A
    // repeated pixel may differ between rows. Compare even the sign of zero.
    internal static int Repeated(ReadOnlySpan<float> stem)
    {
        const int width = 160, channels = 16;
        if (stem.Length != 24 * width * channels) throw new ArgumentException("Unexpected stem shape.");
        var bits = MemoryMarshal.Cast<float, int>(stem);
        int start = width - 1;
        for (int i = 0; i < 24; i++)
        {
            var row = bits.Slice(i * width * channels, width * channels);
            if (i == 0)
            {
                while (start >= 4 && row.Slice((start - 4) * channels, 4 * channels)
                    .SequenceEqual(row.Slice((start - 3) * channels, 4 * channels))) start -= 4;
            }
            else
            {
                while (start < width - 16 && !row.Slice(start * channels, (width - 1 - start) * channels)
                    .SequenceEqual(row[((start + 1) * channels)..])) start += 4;
            }
            if (start >= width - 16) return 0;
        }
        return width - start;
    }

    private bool Run(FixedGraphExecutor executor, Span<byte> arena, CancellationToken ct)
    {
        if (arena.Length < 2 * Plane * sizeof(float)) return false;
        var stem = executor.Buffer(arena, _source);
        int run = Repeated(stem);
        if (run == 0) return false;
        var storage = MemoryMarshal.Cast<byte, float>(arena);
        var a = storage[..Plane];
        var b = storage.Slice(Plane, Plane);
        int height = 24, width = 160, channels = 16;
        int left = width - run, right = width;
        // Three retained columns supply a complete first 3x3 window.
        // The stem begins at a nonnegative arena offset, so copying forwards
        // into the narrower rows at offset zero cannot clobber a later row.
        int removed = run - 3;
        int compact = width - removed;
        for (int r = 0; r < height; r++)
            stem.Slice(r * width * channels, compact * channels).CopyTo(a[(r * compact * channels)..]);

        foreach (ref readonly var stage in _stages.AsSpan())
        {
            ct.ThrowIfCancellationRequested();
            int sx = stage.StrideX, sy = stage.StrideY, radius = stage.Radius;
            if (radius > 0)
            {
                // Save a full receptive field, plus the stride phase. Discard
                // only a multiple of sx so the right edge sees the same taps.
                int allowed = Math.Max(0, right - left - 2 * radius - sx);
                allowed = Math.Min(allowed, width - 10);
                int next = Math.Min(removed, allowed);
                next -= next % (radius == 2 ? 2 : sx);
                if (next < removed)
                {
                    Expand(a, height, channels, compact, left, removed - next);
                    compact += removed - next;
                    removed = next;
                }
                left = (left + radius + sx - 1) / sx;
                right = (right - radius + sx - 1) / sx;
            }

            int outRows = (height + sy - 1) / sy, outWidth = compact / sx;
            int outputs = stage.Layer.Bias.Length;
            var x = a[..(height * compact * channels)];
            var y = b[..(outRows * outWidth * outputs)];
            if (stage.Layer.Depth is { } depth) depth(x, y, height, sy, ct);
            else stage.Layer.Convolution!.Run(executor.Kernels, x, stage.Layer.Bias, y, height, compact, sy, sx, false, ct);
            stage.Activation.Run(y, y, ct);
            var swap = a;
            a = b;
            b = swap;
            height = outRows;
            channels = outputs;
            width /= sx;
            compact = outWidth;
            removed /= sx;
        }
        if (removed != 0) Expand(a, height, channels, compact, left, removed);
        a[..(height * width * channels)].CopyTo(executor.Buffer(arena, _target));
        return true;
    }

    // Walk backwards since both the prefix and the suffix move right. The
    // retained column at left is the source of every inserted pixel.
    internal static void Expand(Span<float> data, int rows, int channels, int width, int left, int count)
    {
        int head = (left + 1) * channels, length = width * channels;
        int gap = count * channels;
        for (int r = rows - 1; r >= 0; r--)
        {
            var src = data.Slice(r * length, length);
            var dst = data.Slice(r * (length + gap), length + gap);
            src[head..].CopyTo(dst[(head + gap)..]);
            src[..head].CopyTo(dst);
            for (int i = 0; i < gap; i += channels)
                dst.Slice(head - channels, channels).CopyTo(dst[(head + i)..]);
        }
    }
}
