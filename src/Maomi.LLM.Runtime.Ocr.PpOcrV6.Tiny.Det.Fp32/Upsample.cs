using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// Nodes 236..240. Both transposed convolutions have kernel = stride = 2,
// no padding and no overlap. One input pixel owns a complete 4x4 logit tile.
internal sealed class Upsample
{
    private const int Side = 160, Plane = Side * Side, Channels = 16, Stride = Side * 4;
    private const int PhaseWeights = Channels * Channels * 2;
    private readonly float[] _packed, _bias, _projection;
    private readonly float _shift;

    internal Upsample(ReadOnlySpan<float> w1, ReadOnlySpan<float> b1, ReadOnlySpan<float> w2, float shift)
    {
        if (w1.Length != 2 * PhaseWeights || b1.Length != Channels || w2.Length != Channels * 4)
            throw new ArgumentException("Invalid Tiny detector upsampling weights.");

        // IOHW -> [vertical phase, hidden pair, input, hidden within pair, horizontal phase].
        // Four consecutive scalars feed four independent sums for the same input vector.
        _packed = new float[w1.Length];
        int p = 0;
        for (int dy = 0; dy < 2; dy++)
        for (int h = 0; h < Channels; h += 2)
        for (int i = 0; i < Channels; i++)
        for (int j = 0; j < 2; j++)
        {
            int offset = (i * Channels + h + j) * 4 + dy * 2;
            _packed[p++] = w1[offset];
            _packed[p++] = w1[offset + 1];
        }
        _bias = b1.ToArray();
        _projection = w2.ToArray();
        _shift = shift;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int startRow, int endRow, CancellationToken ct)
    {
        if (!Avx.IsSupported) throw new PlatformNotSupportedException("Tiny upsampling requires AVX.");
        if (x.Length < Channels * Plane || y.Length < Stride * Stride)
            throw new ArgumentException("Expected a 16x160x160 input and a 640x640 output.");
        if ((uint)startRow > Side) throw new ArgumentOutOfRangeException(nameof(startRow));
        if (endRow < startRow || endRow > Side) throw new ArgumentOutOfRangeException(nameof(endRow));

        // Gather the strided NCHW planes once. Both vertical phases reuse these
        // 512 bytes and have independent output registers and destination rows.
        float* tile = stackalloc float[Channels * 8];
        fixed (float* src = x, dst = y, weights = _packed, bias = _bias, projection = _projection)
        {
            for (int row = startRow; row < endRow; row++)
            {
                ct.ThrowIfCancellationRequested();
                for (int col = 0; col < Side; col += 8)
                {
                    float* input = src + row * Side + col;
                    for (int i = 0; i < Channels; i++)
                        Avx.Store(tile + i * 8, Avx.LoadVector256(input + i * Plane));
                    float* output = dst + row * 4 * Stride + col * 4;
                    Project(tile, weights, bias, projection, _shift, output);
                    Project(tile, weights + PhaseWeights, bias, projection, _shift, output + 2 * Stride);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Project(float* tile, float* weights, float* bias, float* projection,
        float shift, float* output)
    {
        var t0 = Vector256<float>.Zero;
        var t1 = t0;
        var t2 = t0;
        var t3 = t0;
        var b0 = t0;
        var b1 = t0;
        var b2 = t0;
        var b3 = t0;

        // The reference uses separate multiplication and addition in both
        // projections. Add biases after each reduction and keep channel order.
        for (int h = 0; h < Channels; h += 2)
        {
            var left0 = Vector256<float>.Zero;
            var right0 = left0;
            var left1 = left0;
            var right1 = left0;
            for (int i = 0; i < Channels; i++, weights += 4)
            {
                var v = Avx.LoadVector256(tile + i * 8);
                left0 = Avx.Add(left0, Avx.Multiply(v, Avx.BroadcastScalarToVector256(weights)));
                right0 = Avx.Add(right0, Avx.Multiply(v, Avx.BroadcastScalarToVector256(weights + 1)));
                left1 = Avx.Add(left1, Avx.Multiply(v, Avx.BroadcastScalarToVector256(weights + 2)));
                right1 = Avx.Add(right1, Avx.Multiply(v, Avx.BroadcastScalarToVector256(weights + 3)));
            }

            var offset = Avx.BroadcastScalarToVector256(bias + h);
            left0 = Positive(Avx.Add(left0, offset));
            right0 = Positive(Avx.Add(right0, offset));
            AddRow(left0, right0, projection + 4 * h, ref t0, ref t1, ref t2, ref t3);
            AddRow(left0, right0, projection + 4 * h + 2, ref b0, ref b1, ref b2, ref b3);

            offset = Avx.BroadcastScalarToVector256(bias + h + 1);
            left1 = Positive(Avx.Add(left1, offset));
            right1 = Positive(Avx.Add(right1, offset));
            AddRow(left1, right1, projection + 4 * h + 4, ref t0, ref t1, ref t2, ref t3);
            AddRow(left1, right1, projection + 4 * h + 6, ref b0, ref b1, ref b2, ref b3);
        }

        var delta = Vector256.Create(shift);
        StoreRow(output, Avx.Add(t0, delta), Avx.Add(t1, delta), Avx.Add(t2, delta), Avx.Add(t3, delta));
        StoreRow(output + Stride, Avx.Add(b0, delta), Avx.Add(b1, delta), Avx.Add(b2, delta), Avx.Add(b3, delta));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Positive(Vector256<float> value) =>
        Vector256.ConditionalSelect(Vector256.LessThanOrEqual(value, Vector256<float>.Zero),
            Vector256<float>.Zero, value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AddRow(Vector256<float> left, Vector256<float> right, float* weights,
        ref Vector256<float> a, ref Vector256<float> b, ref Vector256<float> c, ref Vector256<float> d)
    {
        var w0 = Avx.BroadcastScalarToVector256(weights);
        var w1 = Avx.BroadcastScalarToVector256(weights + 1);
        a = Avx.Add(a, Avx.Multiply(left, w0));
        b = Avx.Add(b, Avx.Multiply(left, w1));
        c = Avx.Add(c, Avx.Multiply(right, w0));
        d = Avx.Add(d, Avx.Multiply(right, w1));
    }

    // Transpose four vectors of eight lanes into eight groups of four columns.
    // Unpack operates within 128-bit lanes, so the halves initially hold pixels
    // (0,4), (1,5), (2,6), (3,7). The final permutes restore contiguous order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreRow(float* dst, Vector256<float> a, Vector256<float> b,
        Vector256<float> c, Vector256<float> d)
    {
        var ab0 = Avx.UnpackLow(a, b).AsDouble();
        var ab1 = Avx.UnpackHigh(a, b).AsDouble();
        var cd0 = Avx.UnpackLow(c, d).AsDouble();
        var cd1 = Avx.UnpackHigh(c, d).AsDouble();
        var p04 = Avx.UnpackLow(ab0, cd0).AsSingle();
        var p15 = Avx.UnpackHigh(ab0, cd0).AsSingle();
        var p26 = Avx.UnpackLow(ab1, cd1).AsSingle();
        var p37 = Avx.UnpackHigh(ab1, cd1).AsSingle();
        Avx.Store(dst, Avx.Permute2x128(p04, p15, 0x20));
        Avx.Store(dst + 8, Avx.Permute2x128(p26, p37, 0x20));
        Avx.Store(dst + 16, Avx.Permute2x128(p04, p15, 0x31));
        Avx.Store(dst + 24, Avx.Permute2x128(p26, p37, 0x31));
    }
}
