using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// Two stride-two 3x3 stages produce 16 or 24 NCHW planes. A 24-pixel
// patch is consumed in OIHW order, including zero taps on the border.
internal sealed class Spatial
{
    private readonly int _channels, _outputs;
    private readonly float[] _weights;

    internal Spatial(int channels, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)
    {
        _channels = channels;
        _outputs = bias.Length;
        _weights = Tile24.Pack(weights, bias, channels * 9, _outputs);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe bool Same(float* src, int width, int top, int offset, int stride)
    {
        int first = Math.Max(0, offset);
        int length = Math.Min(width, offset + 23 * stride + 3) - first;
        int plane = _channels == 32 ? Stem.RingPlane : width * width;
        float* p = src + first;
        for (int c = 0; c < _channels; c++, p += plane)
        for (int r = 0; r < 3; r++)
        {
            int row = top + r;
            int previous = row - stride;
            float* line = p + (_channels == 32 ? row % Stem.RingRows : row) * width;
            float* prior = p + (_channels == 32 ? previous % Stem.RingRows : previous) * width;
            if (!new ReadOnlySpan<int>(line, length).SequenceEqual(new ReadOnlySpan<int>(prior, length)))
                return false;
        }
        return true;
    }

    internal void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct) =>
        Compute(x, y, start, end, start, 0, ct);

    internal void Downsample(ReadOnlySpan<float> x, Span<float> y, int row, int first, int repeated, CancellationToken ct) =>
        Compute(x, y, row, row + 1, first, repeated, ct);

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Compute(ReadOnlySpan<float> x, Span<float> y, int start, int end, int first, int repeated, CancellationToken ct)
    {
        int side = _channels == 3 ? 320 : 160;
        int plane = side * side;
        const int stride = 2;
        int width = side * stride;
        // Only the Tiny stem supplies five rows. Small supplies complete
        // planes at both stages, including its 48-channel second input.
        bool ring = _channels == 32;
        int sourcePlane = ring ? Stem.RingPlane : width * width;
        if (_channels is not (3 or 32 or 48) || _outputs is not (16 or 24) ||
            x.Length != _channels * sourcePlane || y.Length != _outputs * plane ||
            start < 0 || start >= end || end > side) throw new ArgumentException("Invalid spatial activation.");
        float* patch = stackalloc float[24 * 9 * _channels];
        fixed (float* src = x, dst = y, weights = _weights)
        {
            for (int row = start; row < end; row++)
            {
                ct.ThrowIfCancellationRequested();
                if (repeated == Stem.AllTiles && row > first)
                {
                    for (int i = 0; i < _outputs; i++)
                    {
                        int dest = i * plane + row * side;
                        y.Slice(dest - side, side).CopyTo(y[dest..]);
                    }
                    continue;
                }
                int top = row * stride - 1;
                int line0 = (ring ? top % Stem.RingRows : top) * width;
                int line1 = (ring ? (top + 1) % Stem.RingRows : top + 1) * width;
                int line2 = (ring ? (top + 2) % Stem.RingRows : top + 2) * width;
                for (int col = 0; col < side; col += 24)
                {
                    int left = Math.Min(col, side - 24);
                    int offset = left * stride - 1;
                    // The 49 source pixels fit in three 24-column tiles.
                    int mask = 7 << (Math.Max(0, offset) / 24);
                    if (row > first && top >= stride &&
                        ((repeated & mask) == mask || Same(src, width, top, offset, stride)))
                    {
                        for (int i = 0; i < _outputs; i++)
                        {
                            float* q = dst + row * side + left + i * plane;
                            Avx.Store(q, Avx.LoadVector256(q - side));
                            Avx.Store(q + 8, Avx.LoadVector256(q - side + 8));
                            Avx.Store(q + 16, Avx.LoadVector256(q - side + 16));
                        }
                        continue;
                    }
                    float* p = patch;
                    for (int channel = 0; channel < _channels; channel++)
                    for (int ky = 0; ky < 3; ky++, p += 72)
                    {
                        int r = top + ky;
                        if ((uint)r >= (uint)width)
                        {
                            new Span<float>(p, 72).Clear();
                            continue;
                        }
                        float* line = src + channel * sourcePlane + (ky == 0 ? line0 : ky == 1 ? line1 : line2);
                        for (int j = 0; j < 24; j += 8)
                        {
                            int at = offset + j * 2;
                            var a = Avx.LoadVector256(line + at + 1);
                            var b = Avx.LoadVector256(line + at + 9);
                            var mid = ShuffleEven(a,b);
                            var right = ShuffleOdd(a,b);
                            Avx.Store(p + j + 24, mid);
                            Avx.Store(p + j + 48, right);
                            Avx.Store(p + j, Avx2.PermuteVar8x32(right,
                                Vector256.Create(7,0,1,2,3,4,5,6)).WithElement(0, at < 0 ? 0f : line[at]));
                        }
                    }
                    Tile24.Project(patch, weights, dst + row * side + left, 9 * _channels, _outputs, plane, true);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ShuffleEven(Vector256<float> a, Vector256<float> b) =>
        Avx2.Permute4x64(Avx.Shuffle(a,b,0x88).AsDouble(), 0xd8).AsSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ShuffleOdd(Vector256<float> a, Vector256<float> b) =>
        Avx2.Permute4x64(Avx.Shuffle(a,b,0xdd).AsDouble(), 0xd8).AsSingle();
}
