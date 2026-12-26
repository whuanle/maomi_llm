using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal static class State
{
    public static void Measure()
    {
        var rng = new Random(1143);
        float[] RandomVector(int size) => Enumerable.Range(0, size).Select(_ => (rng.NextSingle() - .5f) * .125f).ToArray();
        var q = RandomVector(128);
        var k = RandomVector(128);
        var v = RandomVector(128);
        Console.WriteLine("heads,round,trial,ms");
        foreach (int heads in new[] { 1, 16, 16 * 18 })
        {
            var state = RandomVector(128 * 128 * heads);
            var other = state.ToArray();
            float[] output = new float[128 * heads], expected = new float[128 * heads];
            for (int round = 0; round <= 12; round++)
            {
                foreach (bool trial in new[] { round % 2 != 0, round % 2 == 0 })
                {
                    var target = trial ? other : state;
                    var result = trial ? output : expected;
                    long start = Stopwatch.GetTimestamp();
                    for (int run = 0; run < 576 / heads; run++)
                    for (int i = 0; i < heads; i++)
                    {
                        var s = target.AsSpan(i * 16384, 16384);
                        var y = result.AsSpan(i * 128, 128);
                        if (trial) Blocked(s, q, k, v, .997f, .53f, y);
                        else IndexTranslateRows.Step(s, q, k, v, .997f, .53f, y);
                    }
                    var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    if (round > 0) Console.WriteLine($"{heads},{round},{trial},{ms:F4}");
                }
                if (!Same(state, other) || !Same(output, expected))
                    throw new InvalidDataException($"Divergence in {heads} heads, round {round}");
            }
        }
        static bool Same(float[] left, float[] right) =>
            MemoryMarshal.AsBytes(left.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(right.AsSpan()));
    }

    // All features are independent. Finish both passes on a 16-feature
    // strip (8 KiB of state) before advancing to the next cache lines.
    private static void Blocked(Span<float> state, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, float decay, float beta, Span<float> output)
    {
        var lines = MemoryMarshal.Cast<float, Vector256<float>>(state);
        var scale = Vector256.Create(decay);
        var factor = Vector256.Create(beta);
        for (int col = 0; col < 16; col += 2)
        {
            Vector256<double> a = default, b = default, c = default, e = default;
            for (int j = 0; j < 128; j++)
            {
                int offset = j * 16 + col;
                var x = lines[offset] *= scale;
                var y = lines[offset + 1] *= scale;
                var key = Vector256.Create(k[j]);
                Accumulate(key * x, key * y, ref a, ref b, ref c, ref e);
            }
            int d = col * 8;
            var left = (Vector256.Create(v[d..]) - Narrow(a, b)) * factor;
            var right = (Vector256.Create(v[(d + 8)..]) - Narrow(c, e)) * factor;
            a = b = c = e = default;
            for (int j = 0; j < 128; j++)
            {
                int offset = j * 16 + col;
                var key = Vector256.Create(k[j]);
                var x = lines[offset] = Avx.Add(lines[offset], Avx.Multiply(key, left));
                var y = lines[offset + 1] = Avx.Add(lines[offset + 1], Avx.Multiply(key, right));
                var query = Vector256.Create(q[j] * .08838834764831845f);
                Accumulate(query * x, query * y, ref a, ref b, ref c, ref e);
            }
            Narrow(a, b).CopyTo(output[d..]);
            Narrow(c, e).CopyTo(output[(d + 8)..]);
        }

        static Vector256<float> Narrow(Vector256<double> x, Vector256<double> y) =>
            Vector256.Create(Avx.ConvertToVector128Single(x), Avx.ConvertToVector128Single(y));

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        static void Accumulate(Vector256<float> x, Vector256<float> y, ref Vector256<double> a,
            ref Vector256<double> b, ref Vector256<double> c, ref Vector256<double> e)
        {
            a += Avx.ConvertToVector256Double(x.GetLower());
            b += Avx.ConvertToVector256Double(x.GetUpper());
            c += Avx.ConvertToVector256Double(y.GetLower());
            e += Avx.ConvertToVector256Double(y.GetUpper());
        }
    }
}
