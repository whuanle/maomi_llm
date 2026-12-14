using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation;

static partial class Suite
{
    private static void CheckActivations(CpuKernelDispatch cpu)
    {
        var rng = new Random(917);
        var x = new float[2051];
        var gamma = new float[x.Length];
        var expected = new float[x.Length];
        const float inverse = .153f;
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = rng.NextSingle() - .5f;
            gamma[i] = rng.NextSingle() - .2f;
            expected[i] = (x[i] * inverse) * gamma[i];
        }
        foreach (var dispatch in new[] { CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }), cpu })
        {
            var values = x.ToArray();
            TranslationActivations.Scale(dispatch, values, inverse, gamma, values);
            Check.True(MemoryMarshal.AsBytes(values.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                "in-place norm scaling");
            values[7] = float.MaxValue;
            values[8] = float.MinValue;
            values[1024] = float.Epsilon;
            TranslationActivations.RequireFinite(dispatch, values, "valid", default);
            Check.Throws<OperationCanceledException>(() =>
                TranslationActivations.RequireFinite(dispatch, values, "valid", new(true)), "finite check cancelled");
            foreach (int i in new[] { 0, 7, 8, 1023, 1024, 2047, 2048, 2050 })
            foreach (float bad in new[] { float.PositiveInfinity, float.NegativeInfinity, float.NaN,
                BitConverter.Int32BitsToSingle(0x7f800001) })
            {
                float old = values[i];
                values[i] = bad;
                Check.Throws<ArithmeticException>(() =>
                    TranslationActivations.RequireFinite(dispatch, values, "invalid", default), "invalid activation");
                values[i] = old;
            }
        }
        Console.WriteLine("PASS finite checks and exact RMS scaling");
    }

    private static void CheckGatedProjection(CpuScheduler scheduler, CpuKernelDispatch cpu)
    {
        const int columns = 6144;
        var random = new Random(429);
        var gate = new byte[2 * 2048 * columns];
        var up = new byte[gate.Length];
        foreach (var bytes in new[] { gate, up })
        {
            random.NextBytes(bytes);
            for (int i = 1; i < bytes.Length; i += 2)
                bytes[i] = (byte)((bytes[i] & 0x81) | 0x3c);
        }
        foreach (var (width, split, reciprocal) in new[] { (2048, false, false), (1536, true, false), (2048, true, true) })
        {
            var projection = new Bf16ParallelProjection(scheduler, 4, split);
            int bytes = 2 * width * columns;
            foreach (int rows in new[] { 1, 2, 3, 27, 37, 513 })
            {
                if (rows == 513 && width != 1536) continue;
                var input = new float[rows * width];
                for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - .5f;
                var expected = new float[rows * columns];
                var other = new float[expected.Length];
                var output = new float[expected.Length + 2];
                Array.Fill(output, float.NaN);
                Check.True(MappedLinear.TryBFloat16(cpu, gate.AsSpan(0, bytes), input, expected, rows, split), "gate");
                Check.True(MappedLinear.TryBFloat16(cpu, up.AsSpan(0, bytes), input, other, rows, split), "up");
                for (int i = 0; i < expected.Length; i++)
                {
                    float x = expected[i];
                    float divisor = 1f + MathF.Exp(-x);
                    expected[i] = (reciprocal ? x * (1f / divisor) : x / divisor) * other[i];
                }
                bool Run(CancellationToken token) => projection.TryGated(gate.AsSpan(0, bytes), up.AsSpan(0, bytes),
                    input, output.AsSpan(1, expected.Length), rows, reciprocal, token);
                Check.True(!Run(default), "gate needs an owner permit");
                scheduler.Execute(ct =>
                {
                    Check.Throws<OperationCanceledException>(() => Run(new(true)), "gate cancelled");
                    Check.True(output.All(float.IsNaN), "gate unwritten before admission");
                    Check.True(Run(ct), "gate admitted");
                });
                Check.True(float.IsNaN(output[0]) && float.IsNaN(output[^1]), "gate guards");
                Check.True(MemoryMarshal.AsBytes(output.AsSpan(1, expected.Length)).SequenceEqual(
                    MemoryMarshal.AsBytes(expected.AsSpan())), $"gate bits {width}/{split}/{rows}");
            }
        }
        CheckGatedLifetime(scheduler, gate, up);
        Console.WriteLine("PASS gated BF16 projections for three families, 1-513 rows, lifetime and exact outputs");
    }

    private static void CheckGatedLifetime(CpuScheduler scheduler, byte[] gate, byte[] up)
    {
        var input = new float[2048];
        var output = new float[6144];
        Array.Fill(input, .25f);
        var pending = new Queue<IThreadPoolWorkItem>();
        using var cancellation = new CancellationTokenSource();
        bool fault = true, cancelDuringQueue = false;
        Bf16ParallelProjection projection = null!;
        projection = new(scheduler, 4, false, item =>
        {
            if (fault) throw new InvalidOperationException("simulated enqueue failure");
            Check.Throws<InvalidOperationException>(() =>
                projection.TryProject(gate, input, output, 1, default), "gate cannot be reentered");
            if (cancelDuringQueue) cancellation.Cancel();
            pending.Enqueue(item);
            return true;
        });
        scheduler.Execute(ct =>
        {
            Check.Throws<ArgumentException>(() => projection.TryGated(gate, up, input,
                MemoryMarshal.Cast<byte, float>(up.AsSpan())[..6144], 1, false, ct), "aliased up");
            Check.Throws<ArgumentException>(() => projection.TryGated(gate, up.AsSpan(1), input,
                output, 1, false, ct), "truncated up");
            Check.Throws<InvalidOperationException>(() =>
                projection.TryGated(gate, up, input, output, 1, false, ct), "gate queue failure");
            fault = false;
            Check.True(projection.TryProject(gate, input, output, 1, ct), "ordinary projection retry");
            var reference = new float[6144];
            Bf16Projection.ProjectColumns(gate, input, reference, 1, 6144, 6144, false, ct);
            Check.True(reference.AsSpan().SequenceEqual(output), "gate cleared after failure");
            while (pending.TryDequeue(out var item)) item.Execute();
            cancelDuringQueue = true;
            Check.Throws<OperationCanceledException>(() =>
                projection.TryGated(gate, up, input, output, 1, false, cancellation.Token), "cancel after pinning");
            Check.Equal(1, scheduler.ActiveCompute, "owner only after cancellation");
            cancelDuringQueue = false;
            Check.True(projection.TryGated(gate, up, input, output, 1, false, ct), "gate retry");
            Check.Equal(3, pending.Count, "bounded late gate helpers");
        });
        Array.Fill(output, 19f);
        while (pending.TryDequeue(out var item)) item.Execute();
        Check.True(output.AsSpan().IndexOfAnyExcept(19f) < 0, "no late gate writes");
        Check.Equal(0, scheduler.ActiveCompute, "gate permits released");
    }
}
