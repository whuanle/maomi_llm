using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

// C x 1 x 1 gate. Pack OIHW to panels of 16 outputs at initialization.
// Old scalar tail sums in double. Each product of two finite float inputs
// is exact in double, so FMA preserves the original accumulation order.
internal sealed class Squeeze : ChannelsLastPlan.IGate
{
    private readonly double[] _panels;
    private readonly float[] _bias;
    private readonly int _inputs;

    internal static readonly Factory Packing = new();

    internal sealed class Factory : ChannelsLastPlan.IGateFactory
    {
        public ulong Bytes(int inputs, int outputs)
            => checked(256UL + (ulong)inputs * (uint)((outputs + 15) & ~15) * sizeof(double) +
                       (uint)outputs * sizeof(float));

        public ChannelsLastPlan.IGate Pack(ReadOnlySpan<float> weights, int inputs, float[] bias, CancellationToken ct)
            => new Squeeze(weights, inputs, bias, ct);
    }

    private Squeeze(ReadOnlySpan<float> weights, int inputs, float[] bias, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (inputs is < 1 or > 480 || bias.Length is < 1 or > 480 || weights.Length != inputs * bias.Length)
            throw new ArgumentException("Unexpected v4 squeeze projection shape.");
        _inputs = inputs;
        _bias = bias;
        _panels = new double[inputs * ((bias.Length + 15) & ~15)];
        for (int i = 0; i < bias.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            for (int k = 0; k < inputs; k++)
                _panels[(i / 16 * inputs + k) * 16 + i % 16] = weights[i * inputs + k];
        }
    }

    public void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        if (x.Length != _inputs || y.Length != _bias.Length || x.Overlaps(y))
            throw new ArgumentException("Unexpected v4 squeeze projection buffers.");
        Span<float> temp = stackalloc float[16];
        ref double packed = ref MemoryMarshal.GetArrayDataReference(_panels);
        for (int i = 0; i < y.Length; i += 16)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(16, y.Length - i);
            _bias.AsSpan(i, count).CopyTo(temp);
            var a = Avx.ConvertToVector256Double(Vector128.Create(temp[..4]));
            var b = Avx.ConvertToVector256Double(Vector128.Create(temp.Slice(4, 4)));
            var c = Avx.ConvertToVector256Double(Vector128.Create(temp.Slice(8, 4)));
            var d = Avx.ConvertToVector256Double(Vector128.Create(temp.Slice(12, 4)));
            nuint offset = (nuint)(i * x.Length);
            for (int k = 0; k < x.Length; k++, offset += 16)
            {
                var v = Vector256.Create((double)x[k]);
                a = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref packed, offset), a);
                b = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref packed, offset + 4), b);
                c = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref packed, offset + 8), c);
                d = Fma.MultiplyAdd(v, Vector256.LoadUnsafe(ref packed, offset + 12), d);
            }
            Avx.ConvertToVector128Single(a).CopyTo(temp);
            Avx.ConvertToVector128Single(b).CopyTo(temp[4..]);
            Avx.ConvertToVector128Single(c).CopyTo(temp[8..]);
            Avx.ConvertToVector128Single(d).CopyTo(temp[12..]);
            temp[..count].CopyTo(y[i..]);
        }
    }
}
