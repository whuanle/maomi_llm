using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    private bool _tokenFast;
    private Value?[]? _tokenBias;
    private float[]?[]? _tokenPanels;

    internal void OptimizeTokens()
    {
        _tokenFast = true;
        FuseOperations();
        for (int i = 0; i + 1 < code.Length; i++)
        {
            var mm = code[i];
            var add = code[i + 1];
            if (mm.Op != Op.MatMul || graph.Consumers[mm.Output] != 1 || graph.Output == mm.Output ||
                mm.Inputs[1].Shape is not [var k, var n] || Constant(mm.Inputs[1]).IsEmpty ||
                k > 8192 || n % 16 != 0 || add.Op != Op.Add) continue;
            var bias = add.Inputs[0].Slot == mm.Output ? add.Inputs[1] :
                add.Inputs[1].Slot == mm.Output ? add.Inputs[0] : null;
            if (bias == null || bias.Shape is not [var width] || width != n || Constant(bias).IsEmpty) continue;
            _tokenBias ??= new Value?[code.Length];
            _tokenBias[i] = bias;
        }
    }

    // Flatten rows only for a shared matrix. Each attention head is passed separately.
    // Each invocation keeps 6 x 16 outputs in twelve YMM accumulators.
    private static void TokenLinear(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> output, int k, int n, bool packed, CancellationToken ct)
    {
        int rows = input.Length / k;
        // With few rows a strided walk down a large row-major matrix is
        // expensive. Visit nearby columns while the same K block is hot.
        // Packed panels already stream linearly. Never split attention heads.
        if (!packed && !bias.IsEmpty && rows <= 48 && n >= 256 && k >= 256)
        {
            int depth = rows <= 12 ? 64 : 128;
            for (int start = 0; start < k; start += depth)
            {
                int width = Math.Min(depth, k - start);
                var block = new PartialK(width, start != 0);
                for (int col = 0; col < n; col += 16)
                {
                    var panel = weights[(start * n + col)..];
                    var offsets = start + width == k ? bias[col..] : default;
                    for (int row = 0; row < rows; row += 6)
                    {
                        ct.ThrowIfCancellationRequested();
                        Tile(input[(row * k + start)..], panel, offsets, output[(row * n + col)..],
                            Math.Min(6, rows - row), k, n, (nuint)n, block);
                    }
                }
            }
            return;
        }

        nuint stride = packed ? 16u : (nuint)n;
        for (int col = 0; col < n; col += 16)
        {
            var panel = weights[(packed ? col * k : col)..];
            var offsets = bias.IsEmpty ? default : bias[col..];
            for (int row = 0; row < rows; row += 6)
            {
                ct.ThrowIfCancellationRequested();
                int count = Math.Min(6, rows - row);
                Tile(input[(row * k)..], panel, offsets, output[(row * n + col)..], count, k, n, stride, default(FullK));
            }
        }
    }

    // A fused MatMul + Add can borrow its intermediate for a single K x 16
    // panel. Keep the scratch local to this invocation and out of the model.
    private static bool TryStreamProjection(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> output, Span<float> intermediate, int k, int n, CancellationToken ct)
    {
        int rows = input.Length / k;
        int panelSize = k * 16; // OptimizeTokens bounds K to 8192.
        if (rows < 128 || k < 256 || n < 256 || intermediate.Length < panelSize) return false;

        var panel = intermediate[^panelSize..];
        if (input.Overlaps(panel)) return false;
        int active = rows;
        if (output.Overlaps(panel, out int offset))
        {
            // When Add reclaims the input, the intermediate is also the
            // destination. Finish the rows containing scratch only after
            // the last panel has been consumed. Only split on tile boundaries.
            if (offset < 0) return false;
            active = offset / n / 6 * 6;
            if (active < 96) return false;
        }

        for (int col = 0; col < n; col += 16)
        {
            ct.ThrowIfCancellationRequested();
            for (int j = 0; j < k; j++)
                weights.Slice(j * n + col, 16).CopyTo(panel[(j * 16)..]);

            for (int row = 0; row < active; row += 6)
            {
                ct.ThrowIfCancellationRequested();
                Tile(input[(row * k)..], panel, bias[col..], output[(row * n + col)..],
                    Math.Min(6, active - row), k, n, 16, default(FullK));
            }
        }
        if (active < rows)
            TokenLinear(input[(active * k)..], weights, bias, output[(active * n)..], k, n, false, ct);
        return true;
    }

    // Attention operands vary by batch and head. Never flatten the batch here.
    private static void TokenMatMul(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> y,
        int m, int k, int n, CancellationToken ct)
    {
        for (int batch = 0; batch < y.Length / (m * n); batch++)
        {
            var left = a.Slice(batch * m * k, m * k);
            var right = b.Slice(batch * k * n, k * n);
            var output = y.Slice(batch * m * n, m * n);
            TokenLinear(left, right, [], output, k, n, false, ct);
        }
    }

    // Value-type specialization keeps the partial-sum loads and K bounds
    // out of the full-panel kernel, without duplicating its FMA loop.
    private readonly struct FullK { }
    private readonly record struct PartialK(int Width, bool Resume);

    private static void Tile<TBlock>(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> output, int rows, int k, int n, nuint stride, TBlock block) where TBlock : struct
    {
        // For the last tile clamp speculative reads to the last valid row.
        // All columns are full vectors and only live rows are stored.
        ref float w = ref MemoryMarshal.GetReference(weights);
        ref float x0 = ref MemoryMarshal.GetReference(input);
        ref float x1 = ref Unsafe.Add(ref x0, Math.Min(1, rows - 1) * k);
        ref float x2 = ref Unsafe.Add(ref x0, Math.Min(2, rows - 1) * k);
        ref float x3 = ref Unsafe.Add(ref x0, Math.Min(3, rows - 1) * k);
        ref float x4 = ref Unsafe.Add(ref x0, Math.Min(4, rows - 1) * k);
        ref float x5 = ref Unsafe.Add(ref x0, Math.Min(5, rows - 1) * k);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default, b4 = default, b5 = default;
        // The arena holds partial sums in the eventual output slots. The
        // first block overwrites stale data, later blocks resume in K order.
        int width = block is PartialK part ? part.Width : k;
        if (block is PartialK { Resume: true })
        {
            a0 = Vector256.Create(output);
            b0 = Vector256.Create(output[8..]);
            if (rows > 1)
            {
                a1 = Vector256.Create(output[n..]);
                b1 = Vector256.Create(output[(n + 8)..]);
            }
            if (rows > 2)
            {
                a2 = Vector256.Create(output[(2 * n)..]);
                b2 = Vector256.Create(output[(2 * n + 8)..]);
            }
            if (rows > 3)
            {
                a3 = Vector256.Create(output[(3 * n)..]);
                b3 = Vector256.Create(output[(3 * n + 8)..]);
            }
            if (rows > 4)
            {
                a4 = Vector256.Create(output[(4 * n)..]);
                b4 = Vector256.Create(output[(4 * n + 8)..]);
            }
            if (rows > 5)
            {
                a5 = Vector256.Create(output[(5 * n)..]);
                b5 = Vector256.Create(output[(5 * n + 8)..]);
            }
        }
        // Walk K with native-width offsets. The two loads share one base
        // address for both packed (stride 16) and row-major weight panels.
        for (nuint p = 0, offset = 0; p < (nuint)width; p++, offset += stride)
        {
            var left = Vector256.LoadUnsafe(ref w, offset);
            var right = Vector256.LoadUnsafe(ref w, offset + 8);
            var v0 = Vector256.Create(Unsafe.Add(ref x0, p));
            a0 = Fma.MultiplyAdd(v0, left, a0);
            b0 = Fma.MultiplyAdd(v0, right, b0);
            var v1 = Vector256.Create(Unsafe.Add(ref x1, p));
            a1 = Fma.MultiplyAdd(v1, left, a1);
            b1 = Fma.MultiplyAdd(v1, right, b1);
            var v2 = Vector256.Create(Unsafe.Add(ref x2, p));
            a2 = Fma.MultiplyAdd(v2, left, a2);
            b2 = Fma.MultiplyAdd(v2, right, b2);
            var v3 = Vector256.Create(Unsafe.Add(ref x3, p));
            a3 = Fma.MultiplyAdd(v3, left, a3);
            b3 = Fma.MultiplyAdd(v3, right, b3);
            var v4 = Vector256.Create(Unsafe.Add(ref x4, p));
            a4 = Fma.MultiplyAdd(v4, left, a4);
            b4 = Fma.MultiplyAdd(v4, right, b4);
            var v5 = Vector256.Create(Unsafe.Add(ref x5, p));
            a5 = Fma.MultiplyAdd(v5, left, a5);
            b5 = Fma.MultiplyAdd(v5, right, b5);
        }
        // Leave partial sums untouched, including signed zeros. Add the
        // projection bias once, after the last FMA of the last block.
        if (block is not PartialK || !bias.IsEmpty)
        {
            var lo = bias.IsEmpty ? Vector256<float>.Zero : Vector256.Create(bias[..8]);
            var hi = bias.IsEmpty ? Vector256<float>.Zero : Vector256.Create(bias[8..16]);
            a0 += lo; b0 += hi;
            a1 += lo; b1 += hi;
            a2 += lo; b2 += hi;
            a3 += lo; b3 += hi;
            a4 += lo; b4 += hi;
            a5 += lo; b5 += hi;
        }
        a0.CopyTo(output);
        b0.CopyTo(output[8..]);
        if (rows == 1) return;
        a1.CopyTo(output[n..]);
        b1.CopyTo(output[(n + 8)..]);
        if (rows == 2) return;
        a2.CopyTo(output[(2 * n)..]);
        b2.CopyTo(output[(2 * n + 8)..]);
        if (rows == 3) return;
        a3.CopyTo(output[(3 * n)..]);
        b3.CopyTo(output[(3 * n + 8)..]);
        if (rows == 4) return;
        a4.CopyTo(output[(4 * n)..]);
        b4.CopyTo(output[(4 * n + 8)..]);
        if (rows == 5) return;
        a5.CopyTo(output[(5 * n)..]);
        b5.CopyTo(output[(5 * n + 8)..]);
    }
}
