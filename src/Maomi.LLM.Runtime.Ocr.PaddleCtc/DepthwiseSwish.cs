using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// PP-OCRv4's early NCHW depthwise layers. Keep the three source rows in
// double precision and round each sum to float before the first activation add.
internal static class DepthwiseSwish
{
    private const int Width = 160;
    private const int Block = 32;

    internal static bool Matches(FixedGraph g, int i)
    {
        var n = g.Nodes[i];
        var next = g.Nodes[i + 1];
        if (next.Activation is null || next.Inputs[0] != n.Output || g.Graph.Consumers[n.Output] != 1 ||
            n is not { Op: FixedOp.Conv, Inputs.Length: 3, Pads: [1, 1, 1, 1],
                Dilations: [1, 1], Strides: [1 or 2, 1] }) return false;

        var input = g.Values[n.Inputs[0]];
        if (input.Constant || input.Shape is not [1, int channels, int h, Width] ||
            n.Groups != channels || g.Values[n.Inputs[1]] is not { TensorSlot: >= 0, Shape: [int outputs, 1, 3, 3] } ||
            outputs != channels || g.Values[n.Inputs[2]] is not { TensorSlot: >= 0, Elements: var count } ||
            count != channels || !g.Values[n.Output].Shape.AsSpan().SequenceEqual([1, channels, (h - 1) / n.Strides[0] + 1, Width]))
            return false;

        // Forward traversal can overwrite already cached rows, never future rows.
        int delta = g.Offsets[g.Nodes[i + ClippedSwish.Length].Output] - g.Offsets[n.Inputs[0]];
        return delta <= 0 || delta >= input.Elements * sizeof(float);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> output, int height, int stride, ClippedSwish swish, CancellationToken ct)
    {
        int channels = bias.Length;
        if (height <= 0 || stride is not (1 or 2) || channels <= 0 ||
            input.Length != checked(channels * height * Width) || weights.Length != checked(channels * 9) ||
            output.Length != checked(channels * ((height - 1) / stride + 1) * Width) ||
            (input.Overlaps(output, out int delta) && delta > 0) || weights.Overlaps(output) || bias.Overlaps(output))
            throw new ArgumentException("Invalid depthwise activation buffers.");
        ct.ThrowIfCancellationRequested();
        int repeated = Avx2Convolution.RepeatedColumns(input, Width, height, 1, out int first, ct);
        // A run of r+1 equal inputs contains r-1 equal three-tap windows.
        int skip = Math.Max(0, repeated - 2) / Block * Block;
        int width = Width - skip;
        int gap = first + 1;
        // Any cut from gap-2 through gap+1 removes the same identical samples.
        int split = skip == 0 ? 0 : (gap + 1) & ~3;
        var activation = swish.Broadcast();
        int rows = (height - 1) / stride + 1;
        const int pitch = Width + 2;
        Span<double> ring = stackalloc double[3 * pitch];
        ring.Clear();
        ref double cache = ref MemoryMarshal.GetReference(ring);
        ref float src = ref MemoryMarshal.GetReference(input);
        for (int c = 0; c < channels; c++)
        {
            var initial = Vector256.Create((double)bias[c]);
            int loaded = 0;
            for (int y = 0; y < rows; y++)
            {
                ct.ThrowIfCancellationRequested();
                int top = y * stride - 1;
                int end = Math.Min(height, top + 3);
                for (; loaded < end; loaded++)
                {
                    int start = loaded % 3 * pitch + 1;
                    int pos = (c * height + loaded) * Width;
                    for (int x = 0; x < split; x += 4)
                        Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref src, (nuint)(pos + x)))
                            .StoreUnsafe(ref cache, (nuint)(start + x));
                    for (int x = split; x < width; x += 4)
                        Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref src, (nuint)(pos + x + skip)))
                            .StoreUnsafe(ref cache, (nuint)(start + x));
                }
                var row = output.Slice((c * rows + y) * Width, Width);
                for (int x = 0; x < width; x += Block)
                {
                    var a0 = initial; var a1 = initial; var a2 = initial; var a3 = initial;
                    var a4 = initial; var a5 = initial; var a6 = initial; var a7 = initial;
                    for (int r = Math.Max(0, top); r < end; r++)
                    {
                        int k = c * 9 + (r - top) * 3;
                        for (int dx = 0; dx < 3; dx++)
                        {
                            ref double p = ref Unsafe.Add(ref cache, r % 3 * pitch + x + dx);
                            var w = Vector256.Create((double)weights[k + dx]);
                            // Omit out-of-bounds taps even for negative zero or nonfinite weights.
                            var left = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p), w, a0);
                            a0 = x == 0 && dx == 0 ? Avx.Blend(left, a0, 1) : left;
                            a1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 4), w, a1);
                            a2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 8), w, a2);
                            a3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 12), w, a3);
                            a4 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 16), w, a4);
                            a5 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 20), w, a5);
                            a6 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 24), w, a6);
                            var right = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref p, 28), w, a7);
                            a7 = x + Block == width && dx == 2 ? Avx.Blend(right, a7, 8) : right;
                        }
                    }
                    activation.Apply(Pair(a0, a1)).CopyTo(row[x..]);
                    activation.Apply(Pair(a2, a3)).CopyTo(row[(x + 8)..]);
                    activation.Apply(Pair(a4, a5)).CopyTo(row[(x + 16)..]);
                    activation.Apply(Pair(a6, a7)).CopyTo(row[(x + 24)..]);
                }
                if (skip != 0)
                {
                    row.Slice(gap, width - gap).CopyTo(row[(gap + skip)..]);
                    row.Slice(gap, skip).Fill(row[gap - 1]);
                }
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Pair(Vector256<double> lo, Vector256<double> hi) =>
        Vector256.Create(Avx.ConvertToVector128Single(lo), Avx.ConvertToVector128Single(hi));
}
