using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

// CT2 stores one multiplier per weight row. Inputs are quantized dynamically per token.
internal sealed partial class Linear(Memory<byte> data, float[] scales, float[] bias, int width)
{
#if NET10_0_OR_GREATER
    private readonly int[]? _correction = AvxVnni.IsSupported && width is > 0 and <= 3072 &&
        width % 64 == 0 && scales.Length % 16 == 0 && bias.Length == scales.Length && data.Length == (long)width * scales.Length
        ? Pack(data.Span, width) : null;
#endif

    internal void Embed(int id, ReadOnlySpan<float> position, Span<float> output)
    {
#if NET10_0_OR_GREATER
        if (_correction is not null)
        {
            EmbedPacked(id, position, output);
            return;
        }
#endif
        var row = MemoryMarshal.Cast<byte, sbyte>(data.Span.Slice(id * width, width));
        float scale = MathF.Sqrt(width) / scales[id];
        for (int i = 0; i < width; i++) output[i] = row[i] * scale + position[i];
    }

    internal void Project(ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
    {
        if (width % 64 != 0) throw new InvalidDataException("Unexpected projection width.");
        int columns = scales.Length;
        var weights = MemoryMarshal.Cast<byte, sbyte>(data.Span);
#if NET10_0_OR_GREATER
        if (_correction is not null)
        {
            ProjectPacked(input, output, rows, _correction, ct, 0, columns);
            return;
        }
#endif
        Span<sbyte> q = stackalloc sbyte[4 * width];
        Span<float> factors = stackalloc float[4];
        for (int first = 0; first < rows; first += 4)
        {
            ct.ThrowIfCancellationRequested();
            int n = Math.Min(4, rows - first);
            for (int r = 0; r < n; r++)
            {
                var x = input.Slice((first + r) * width, width);
                float max = 0;
                for (int i = 0; i < width; ++i) max = Math.Max(max, MathF.Abs(x[i]));
                float multiplier = max == 0 ? 1 : 127f / max;
                factors[r] = 1 / multiplier;
                var dst = q.Slice(r * width, width);
                for (int i = 0; i < width; ++i) dst[i] = (sbyte)MathF.Round(x[i] * multiplier);
            }
            for (int col = 0; col < columns; ++col)
            {
                var w = weights.Slice(col * width, width);
                int offset = first * columns + col;
                if (Avx2.IsSupported && n == 4)
                {
                    var (a, b, c, d) = Four(w, q);
                    float scale = scales[col], add = bias[col];
                    output[offset] = a * factors[0] / scale + add;
                    output[offset + columns] = b * factors[1] / scale + add;
                    output[offset + 2 * columns] = c * factors[2] / scale + add;
                    output[offset + 3 * columns] = d * factors[3] / scale + add;
                }
                else if (Avx2.IsSupported && n == 2)
                {
                    var (a, b) = Two(w, q);
                    output[offset] = a * factors[0] / scales[col] + bias[col];
                    output[offset + columns] = b * factors[1] / scales[col] + bias[col];
                }
                else
                {
                    for (int r = 0; r < n; ++r)
                        output[offset + r * columns] = Dot(w, q.Slice(r * width, width)) * factors[r] / scales[col] + bias[col];
                }
            }
        }
    }

    // The pinned weights and quantized inputs are in [-127,127], so the signed 16-bit
    // intermediate from two products cannot saturate. All projection widths are multiples of 64.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Accumulate(Vector256<int> sum, Vector256<sbyte> w, Vector256<sbyte> x)
    {
#if NET10_0_OR_GREATER
        if (AvxVnni.IsSupported)
            return AvxVnni.MultiplyWideningAndAdd(sum, Avx2.Abs(x), Avx2.Sign(w, x));
#endif
        var pairs = Avx2.MultiplyAddAdjacent(Avx2.Abs(x), Avx2.Sign(w, x));
        return Avx2.Add(sum, Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1)));
    }

    private static int Dot(ReadOnlySpan<sbyte> w, ReadOnlySpan<sbyte> x)
    {
        if (!Avx2.IsSupported)
        {
            int sum = 0;
            for (int i = 0; i < w.Length; i++) sum += w[i] * x[i];
            return sum;
        }
        ref sbyte a = ref MemoryMarshal.GetReference(w), b = ref MemoryMarshal.GetReference(x);
        var s0 = Vector256<int>.Zero;
        var s1 = s0;
        for (nuint i = 0; i < (nuint)w.Length; i += 64)
        {
            s0 = Accumulate(s0, Vector256.LoadUnsafe(ref a, i), Vector256.LoadUnsafe(ref b, i));
            s1 = Accumulate(s1, Vector256.LoadUnsafe(ref a, i + 32), Vector256.LoadUnsafe(ref b, i + 32));
        }
        return Vector256.Sum(s0 + s1);
    }

    private static (int, int) Two(ReadOnlySpan<sbyte> weights, ReadOnlySpan<sbyte> x)
    {
        nuint stride = (nuint)weights.Length;
        ref sbyte a = ref MemoryMarshal.GetReference(weights), b = ref MemoryMarshal.GetReference(x);
        var s0 = Vector256<int>.Zero;
        var s1 = s0;
        for (nuint i = 0; i < stride; i += 32)
        {
            var w = Vector256.LoadUnsafe(ref a, i);
            s0 = Accumulate(s0, w, Vector256.LoadUnsafe(ref b, i));
            s1 = Accumulate(s1, w, Vector256.LoadUnsafe(ref b, i + stride));
        }
        return (Vector256.Sum(s0), Vector256.Sum(s1));
    }

    private static (int, int, int, int) Four(ReadOnlySpan<sbyte> weights, ReadOnlySpan<sbyte> x)
    {
        nuint stride = (nuint)weights.Length;
        ref sbyte a = ref MemoryMarshal.GetReference(weights), b = ref MemoryMarshal.GetReference(x);
        var s0 = Vector256<int>.Zero;
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        for (nuint i = 0; i < stride; i += 32)
        {
            var w = Vector256.LoadUnsafe(ref a, i);
            s0 = Accumulate(s0, w, Vector256.LoadUnsafe(ref b, i));
            s1 = Accumulate(s1, w, Vector256.LoadUnsafe(ref b, i + stride));
            s2 = Accumulate(s2, w, Vector256.LoadUnsafe(ref b, i + 2 * stride));
            s3 = Accumulate(s3, w, Vector256.LoadUnsafe(ref b, i + 3 * stride));
        }
        return (Vector256.Sum(s0), Vector256.Sum(s1), Vector256.Sum(s2), Vector256.Sum(s3));
    }
}
