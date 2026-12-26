using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Translation;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (!Avx2.IsSupported || !Fma.IsSupported) throw new PlatformNotSupportedException();
if (args is ["--state"])
{
    State.Measure();
    return;
}
var rng = new Random(12345);
Console.WriteLine("width,columns,rows,segmented,round,trial,ms");
foreach (var (width, columns) in new[] { (2048, 6144), (6144, 2048), (1536, 6144), (2048, 32768) })
{
    var weights = new ushort[width * columns];
    for (int j = 0; j < weights.Length; j++)
        weights[j] = (ushort)(BitConverter.SingleToUInt32Bits(rng.NextSingle() - .5f) >> 16);
    foreach (bool segmented in new[] { true, false })
    foreach (int rows in new[] { 1, 2, 3 })
    {
        var input = new float[width * rows];
        for (int j = 0; j < input.Length; j++) input[j] = rng.NextSingle() - .5f;
        var actual = new float[columns * rows];
        var expected = new float[actual.Length];
        for (int round = 0; round <= 8; round++)
        {
            foreach (bool trial in new[] { round % 2 != 0, round % 2 == 0 })
            {
                long start = Stopwatch.GetTimestamp();
                if (trial) Trial(weights, input, actual, width, columns, rows, segmented ? 256 : width);
                else Bf16Projection.ProjectColumns(MemoryMarshal.AsBytes(weights.AsSpan()), input, expected,
                    rows, columns, columns, segmented, default);
                var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                if (round > 0) Console.WriteLine($"{width},{columns},{rows},{segmented},{round},{trial},{ms:F4}");
            }
            if (!MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())))
                throw new InvalidDataException($"Mismatch {width}/{columns}/{rows}/{segmented}");
            Array.Fill(actual, float.NaN);
        }
    }
}

// Two adjacent output columns share each pair of 8-float activation loads.
// Permuting the middle 64-bit lanes keeps FMA order identical after AVX2 unpack.
static void Trial(ReadOnlySpan<ushort> weights, ReadOnlySpan<float> input, Span<float> output,
    int width, int columns, int rows, int step)
{
    ref ushort w = ref MemoryMarshal.GetReference(weights);
    ref float x = ref MemoryMarshal.GetReference(input);
    for (int col = 0; col < columns; col += 2)
    {
        Vector256<double> sum = default;
        Vector128<double> last = default;
        for (int start = 0; start < width; start += step)
        {
            Vector256<float> a = default, b = default, c = default, d = default, e = default, f = default;
            for (int k = start; k < start + step; k += 16)
            {
                var left = Avx2.Permute4x64(Vector256.LoadUnsafe(ref w, (nuint)(col * width + k)).AsUInt64(), 0xd8).AsUInt16();
                var right = Avx2.Permute4x64(Vector256.LoadUnsafe(ref w, (nuint)((col + 1) * width + k)).AsUInt64(), 0xd8).AsUInt16();
                var l0 = Avx2.UnpackLow(Vector256<ushort>.Zero, left).AsSingle();
                var r0 = Avx2.UnpackLow(Vector256<ushort>.Zero, right).AsSingle();
                var l1 = Avx2.UnpackHigh(Vector256<ushort>.Zero, left).AsSingle();
                var r1 = Avx2.UnpackHigh(Vector256<ushort>.Zero, right).AsSingle();
                Pair(ref x, k, l0, r0, l1, r1, ref a, ref b);
                if (rows >= 2) Pair(ref x, k + width, l0, r0, l1, r1, ref c, ref d);
                if (rows == 3) Pair(ref x, k + 2 * width, l0, r0, l1, r1, ref e, ref f);
            }
            sum += Avx.ConvertToVector256Double(Reduce(a, b, c, d));
            if (rows == 3) last += Sse2.ConvertToVector128Double(Reduce(e, f, default, default));
        }
        var first = Avx.ConvertToVector128Single(sum);
        output[col] = first[0];
        output[col + 1] = first[1];
        if (rows >= 2)
        {
            output[columns + col] = first[2];
            output[columns + col + 1] = first[3];
        }
        if (rows == 3)
        {
            output[2 * columns + col] = (float)last[0];
            output[2 * columns + col + 1] = (float)last[1];
        }
    }
}

[System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
static void Pair(ref float x, int k, Vector256<float> l0, Vector256<float> r0, Vector256<float> l1,
    Vector256<float> r1, ref Vector256<float> a, ref Vector256<float> b)
{
    var u = Vector256.LoadUnsafe(ref x, (nuint)k);
    var v = Vector256.LoadUnsafe(ref x, (nuint)(k + 8));
    a = Fma.MultiplyAdd(l1, v, Fma.MultiplyAdd(l0, u, a));
    b = Fma.MultiplyAdd(r1, v, Fma.MultiplyAdd(r0, u, b));
}

[System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
static Vector128<float> Reduce(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
{
    var p = Avx.UnpackLow(a, b);
    var q = Avx.UnpackHigh(a, b);
    var r = Avx.UnpackLow(c, d);
    var s = Avx.UnpackHigh(c, d);
    var u = Avx.Shuffle(p, r, 0x44);
    var v = Avx.Shuffle(p, r, 0xee);
    var w = Avx.Shuffle(q, s, 0x44);
    var z = Avx.Shuffle(q, s, 0xee);
    return Vector128<float>.Zero + u.GetLower() + v.GetLower() + w.GetLower() + z.GetLower()
        + u.GetUpper() + v.GetUpper() + w.GetUpper() + z.GetUpper();
}
