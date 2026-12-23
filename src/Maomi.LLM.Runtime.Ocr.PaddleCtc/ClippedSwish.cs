using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// PP-OCRv4 exports each affine hard swish as seven separate FP32 operations.
// Keep the original order, including the division and the two separate adds.
internal sealed class ClippedSwish(float offset, float bias, float lower, float upper,
    float divisor, float scale, float shift)
{
    internal const int Length = 7;

    internal static void Prepare(FixedGraph g, GraphSlots slots, CancellationToken ct)
    {
        for (int i = 0; i <= g.Nodes.Length - Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            var activation = Create(g, i, slots);
            if (activation is null) continue;
            g.Nodes[i].Activation = activation;
            i += Length - 1;
        }
    }

    // A packed convolution may target the final activation slot directly.
    // In that case its original output slot is never read or written.
    internal static ClippedSwish? Create(FixedGraph g, int i, GraphSlots slots, bool direct = false)
    {
        if (i < 0 || i > g.Nodes.Length - Length || !Matches(g, i, direct)) return null;
        var nodes = g.Nodes;
        float min = slots.Scalar(g.Values[nodes[i + 2].Inputs[1]]);
        float max = slots.Scalar(g.Values[nodes[i + 2].Inputs[2]]);
        if (!float.IsFinite(min) || !float.IsFinite(max) || min > max) return null;
        return new(
            slots.Scalar(g.Values[nodes[i].Inputs[1]]),
            slots.Scalar(g.Values[nodes[i + 1].Inputs[1]]), min, max,
            slots.Scalar(g.Values[nodes[i + 4].Inputs[1]]),
            slots.Scalar(g.Values[nodes[i + 5].Inputs[0]]),
            slots.Scalar(g.Values[nodes[i + 6].Inputs[1]]));
    }

    private static bool Matches(FixedGraph g, int i, bool direct)
    {
        var nodes = g.Nodes.AsSpan(i, Length);
        if (nodes is not [{ Op: FixedOp.Add }, { Op: FixedOp.Add }, { Op: FixedOp.Clip },
            { Op: FixedOp.Mul }, { Op: FixedOp.Div }, { Op: FixedOp.Mul }, { Op: FixedOp.Add }])
            return false;

        int input = nodes[0].Inputs[0];
        var source = g.Values[input];
        bool Scalar(int id) => g.Values[id] is { TensorSlot: >= 0, Elements: 1 };
        if (source.Constant || !Scalar(nodes[0].Inputs[1]) ||
            nodes[1].Inputs[0] != nodes[0].Output || !Scalar(nodes[1].Inputs[1]) ||
            nodes[2].Inputs[0] != nodes[1].Output || !Scalar(nodes[2].Inputs[1]) || !Scalar(nodes[2].Inputs[2]) ||
            nodes[3].Inputs[0] != nodes[0].Output || nodes[3].Inputs[1] != nodes[2].Output ||
            nodes[4].Inputs[0] != nodes[3].Output || !Scalar(nodes[4].Inputs[1]) ||
            nodes[5].Inputs[1] != nodes[4].Output || !Scalar(nodes[5].Inputs[0]) ||
            nodes[6].Inputs[0] != nodes[5].Output || !Scalar(nodes[6].Inputs[1]))
            return false;

        // No skipped result may escape the chain. The planner can reuse the
        // source slot for the final tensor, but partial overlap would clobber reads.
        for (int j = 0; j < Length; j++)
        {
            int id = nodes[j].Output;
            if (!source.Shape.AsSpan().SequenceEqual(g.Values[id].Shape)) return false;
            if (j < Length - 1 && g.Graph.Consumers[id] != (j == 0 ? 2 : 1)) return false;
        }
        int distance = Math.Abs(g.Offsets[input] - g.Offsets[nodes[^1].Output]);
        return direct || distance == 0 || distance >= source.Elements * sizeof(float);
    }

    internal readonly struct Vectors(float offset, float bias, float lower, float upper,
        float divisor, float scale, float shift)
    {
        private readonly Vector256<float> add = Vector256.Create(offset);
        private readonly Vector256<float> gateBias = Vector256.Create(bias);
        private readonly Vector256<float> min = Vector256.Create(lower);
        private readonly Vector256<float> max = Vector256.Create(upper);
        private readonly Vector256<float> denominator = Vector256.Create(divisor);
        private readonly Vector256<float> multiplier = Vector256.Create(scale);
        private readonly Vector256<float> tail = Vector256.Create(shift);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal Vector256<float> Apply(Vector256<float> input)
        {
            var value = input + add;
            var gate = Avx.Min(max, Avx.Max(min, value + gateBias));
            var product = value * gate / denominator;
            return multiplier * product + tail;
        }
    }

    internal Vectors Broadcast() => new(offset, bias, lower, upper, divisor, scale, shift);

    // The packed 1x1 result is still compact. Activate the two retained runs
    // directly into the final row, then broadcast the already activated column.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void RunExpanded(ReadOnlySpan<float> x, Span<float> y, int width, int start, int skip, CancellationToken ct)
    {
        if (width is < 16 or > 512 || skip < 8 || skip >= width || start < 1 || start > width - skip ||
            y.Length % width != 0 || x.Length != y.Length || x.Overlaps(y))
            throw new ArgumentException("Invalid compact activation buffers.");
        int kept = width - skip;
        var vectors = Broadcast();
        for (int src = 0, dst = 0; dst < y.Length; src += kept, dst += width)
        {
            ct.ThrowIfCancellationRequested();
            var row = y.Slice(dst, width);
            if (kept < 8 || !Avx2.IsSupported)
            {
                Run(x.Slice(src, start), row[..start], ct);
                Run(x.Slice(src + start, kept - start), row[(start + skip)..], ct);
            }
            else
            {
                // Overlap the last vector at either end of the compact row.
                // Extra lanes land inside the gap, which is filled last.
                ref float p = ref Unsafe.Add(ref MemoryMarshal.GetReference(x), src);
                for (int j = 0; j < start; j += 8)
                {
                    int i = Math.Min(j, kept - 8);
                    vectors.Apply(Vector256.LoadUnsafe(ref p, (nuint)i)).CopyTo(row[i..]);
                }
                for (int j = kept; j > start; j -= 8)
                {
                    int i = Math.Max(0, j - 8);
                    vectors.Apply(Vector256.LoadUnsafe(ref p, (nuint)i)).CopyTo(row[(i + skip)..]);
                }
            }
            row.Slice(start, skip).Fill(row[start - 1]);
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        if (x.Length != y.Length || (x.Overlaps(y, out int overlap) && overlap != 0))
            throw new ArgumentException("Invalid activation buffers.");
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (Avx2.IsSupported)
        {
            var vectors = Broadcast();
            // Eight independent vectors keep the divide pipeline busy. All
            // seven arithmetic steps and the cancellation interval stay intact.
            ref float src = ref MemoryMarshal.GetReference(x);
            ref float dst = ref MemoryMarshal.GetReference(y);
            for (; i <= x.Length - 64; i += 64)
            {
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 8))).StoreUnsafe(ref dst, (nuint)(i + 8));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 16))).StoreUnsafe(ref dst, (nuint)(i + 16));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 24))).StoreUnsafe(ref dst, (nuint)(i + 24));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 32))).StoreUnsafe(ref dst, (nuint)(i + 32));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 40))).StoreUnsafe(ref dst, (nuint)(i + 40));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 48))).StoreUnsafe(ref dst, (nuint)(i + 48));
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)(i + 56))).StoreUnsafe(ref dst, (nuint)(i + 56));
            }
            for (; i <= x.Length - 8; i += 8)
            {
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                vectors.Apply(Vector256.LoadUnsafe(ref src, (nuint)i)).StoreUnsafe(ref dst, (nuint)i);
            }
        }
        for (; i < x.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            float value = x[i] + offset;
            float gate = Math.Clamp(value + bias, lower, upper);
            y[i] = scale * (value * gate / divisor) + shift;
        }
        ct.ThrowIfCancellationRequested();
    }
}
