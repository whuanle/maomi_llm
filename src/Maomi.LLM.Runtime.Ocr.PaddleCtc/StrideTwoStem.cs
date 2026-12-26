using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// Tiny's second stride-two convolution. Gather three output rows in OIHW
// order so the strict 1x1 kernel can reuse every patch for all 48 filters.
internal static class StrideTwoStem
{
    internal const int Bytes = (24 * 9 + 48) * 3 * 80 * sizeof(float);

    internal static bool Matches(FixedGraph graph, FixedNode node) =>
        node is { Op: FixedOp.Conv, Groups: 1, Inputs.Length: 3, Strides: [2, 2],
            Pads: [1, 1, 1, 1], Dilations: [1, 1] } &&
        graph.Values[node.Inputs[0]].Shape is [1, 24, 24, 160] &&
        graph.Values[node.Inputs[1]].Shape is [48, 24, 3, 3] &&
        graph.Values[node.Inputs[2]].Elements == 48 &&
        graph.Values[node.Output].Shape is [1, 48, 12, 80];

    internal static void Run(ReadOnlySpan<float> x, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> y, Span<byte> scratch, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        int repeated = Avx2Convolution.RepeatedColumns(x, 160, 24, 1, out int start, ct);
        // Windows centered at 2*q must lie entirely inside [start-1, start+repeated).
        // Retain the first such window. Three rows must contain complete 12-pixel tiles.
        int first = (start + 1) / 2 + 1;
        int skip = Math.Max(0, (start + repeated - 2) / 2 - first + 1) / 4 * 4;
        int width = 80 - skip;
        var data = MemoryMarshal.Cast<byte, float>(scratch);
        var patch = data[..(24 * 9 * 3 * width)];
        var result = data.Slice(patch.Length, 48 * 3 * width);
        for (int row = 0; row < 12; row += 3)
        {
            for (int i = 0; i < 24; i++)
            {
                ct.ThrowIfCancellationRequested();
                for (int dy = 0; dy < 3; dy++)
                for (int r = 0; r < 3; r++)
                {
                    int source = (row + r) * 2 + dy - 1;
                    int pos = ((i * 9 + dy * 3) * 3 + r) * width;
                    var a = patch.Slice(pos, width);
                    var b = patch.Slice(pos + 3 * width, width);
                    var c = patch.Slice(pos + 6 * width, width);
                    if (source < 0) { a.Clear(); b.Clear(); c.Clear(); continue; }
                    var line = x.Slice((i * 24 + source) * 160, 160);
                    a[0] = 0;
                    b[0] = line[0];
                    c[0] = line[1];
                    for (int j = 1; j < width; j++)
                    {
                        int center = 2 * (j < first ? j : j + skip);
                        a[j] = line[center - 1];
                        b[j] = line[center];
                        c[j] = line[center + 1];
                    }
                }
            }
            Avx2Convolution.Pointwise(patch, weights, bias, result, 3 * width, ct);
            for (int o = 0; o < 48; o++)
            for (int r = 0; r < 3; r++)
            {
                var from = result.Slice((o * 3 + r) * width, width);
                var to = y.Slice((o * 12 + row + r) * 80, 80);
                if (skip == 0) { from.CopyTo(to); continue; }
                from[..first].CopyTo(to);
                to.Slice(first, skip).Fill(from[first - 1]);
                from[first..].CopyTo(to[(first + skip)..]);
            }
        }
    }
}
