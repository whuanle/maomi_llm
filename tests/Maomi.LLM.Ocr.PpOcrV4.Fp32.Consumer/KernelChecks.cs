#if CHECK_LEGACY
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

internal static class KernelChecks
{
    internal static void Run(CpuKernelDispatch cpu)
    {
        if (!cpu.UsesFp32Fma) return;
        var rng = new Random(20261222);
        float[] Data(int count)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++) a[i] = rng.NextSingle() * 2 - 1;
            return a;
        }
        static void Same(string name, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
        {
            if (!MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)))
                throw new InvalidDataException(name + " FP32 mismatch.");
        }

        // Node 197 consumes compact six-pixel groups. Test the sign of zero in
        // the pre-activation logits, before any nonzero offset can hide it.
        {
            const int channels = 480;
            var weights = Data(channels * channels);
            var bias = Data(channels);
            bias[0] = bias[1] = -0f;
            weights.AsSpan(0, channels).Fill(1f);
            weights.AsSpan(channels, channels).Fill(-1f);
            var reference = PackedConvolution.Pack(weights, channels, channels, 1, false);
            var gated = new GatedPoint(weights, bias);
            foreach (int rows in new[] { 6, 12, 78, 474, 480 })
            {
                var input = Data(rows * channels + 1).AsSpan(1);
                if (rows == 6) input.Fill(-0f);
                else if (rows != 12)
                {
                    for (int r = 0; r < rows; r++)
                    for (int c = 0; c < channels; c += 3)
                        input[r * channels + c] = (r & 1) == 0 ? 0f : -0f;
                    // The only active bit of this channel occurs in the very last row.
                    input[^channels] = float.Epsilon;
                }
                var expected = new float[input.Length];
                var actual = new float[input.Length + 1].AsSpan(1);
                reference.Run(cpu, input, bias, expected, 1, rows, 1, 1);
                gated.Run(input, actual, default);
                Same("Gated projection", expected, actual);
                if (rows == 6 && (!float.IsNegative(actual[0]) || float.IsNegative(actual[1])))
                    throw new InvalidDataException("Signed zero was lost.");
            }
            // Isolate a single active bit so a normal-sized product cannot
            // round away a mask error. Output zero has unit weights and -0 bias.
            var tiny = new float[channels * 6];
            var logits = new float[tiny.Length];
            tiny[^1] = float.Epsilon;
            gated.Run(tiny, logits, default);
            if (BitConverter.SingleToInt32Bits(logits[^channels]) != 1)
                throw new InvalidDataException("Lost the last subnormal channel.");
            var block = Data(channels * 6);
            try
            {
                gated.Run(block, block, default);
                throw new InvalidDataException("Overlapping gated projection accepted.");
            }
            catch (ArgumentException) { }
            try
            {
                gated.Run(block, new float[block.Length], new CancellationToken(true));
                throw new InvalidDataException("Cancelled gated projection completed.");
            }
            catch (OperationCanceledException) { }
        }

        // Deliberately unaligned inputs and outputs exercise every border and both row strides.
        foreach (var (channels, height, stride) in new[] { (240,12,1), (240,12,2), (480,6,1), (480,6,2), (480,3,1) })
        {
            var input = Data(height * 80 * channels + 1).AsSpan(1);
            var weights = Data(channels * 25);
            var bias = Data(channels);
            var expected = new float[height / stride * 80 * channels];
            var actual = new float[expected.Length + 1].AsSpan(1);
            PackedConvolution.Pack(weights, channels, channels, 5, true)
                .Run(cpu, input, bias, expected, height, 80, stride, 1);
            new DepthFive(channels, weights, bias).Run(input, actual, height, stride, default);
            Same("Depthwise", expected, actual);
        }
        foreach (int width in new[] { 10, 12, 14, 16, 18, 34, 62, 78 })
        {
            const int channels = 240;
            var input = Data(12 * width * channels + 1).AsSpan(1);
            var weights = Data(channels * 25);
            var bias = Data(channels);
            var expected = new float[input.Length];
            var actual = new float[expected.Length + 1].AsSpan(1);
            PackedConvolution.Pack(weights, channels, channels, 5, true)
                .Run(cpu, input, bias, expected, 12, width, 1, 1);
            new DepthFive(channels, weights, bias).Run(input, actual, 12, 1, default);
            Same("Compact depthwise", expected, actual);
        }
        {
            var stem = new float[24 * 160 * 16];
            if (StripePlan.Repeated(stem) < 150) throw new InvalidDataException("Missed constant suffix.");
            stem[^1] = -0f;
            if (StripePlan.Repeated(stem) != 0) throw new InvalidDataException("Missed last channel sign.");
            stem[^1] = float.Epsilon;
            if (StripePlan.Repeated(stem) != 0) throw new InvalidDataException("Missed last channel bit.");
            if (StripePlan.Repeated(Data(stem.Length)) != 0) throw new InvalidDataException("False repeat.");
        }
        foreach (int left in new[] { 0, 1, 18, 19 })
        foreach (int gap in new[] { 1, 2, 4, 60 })
        {
            const int rows = 12, width = 20, channels = 240;
            var source = Data(rows * width * channels);
            var storage = new float[rows * (width + gap) * channels];
            source.CopyTo(storage, 0);
            StripePlan.Expand(storage, rows, channels, width, left, gap);
            for (int r = 0; r < rows; r++)
            for (int c = 0; c < width + gap; c++)
            {
                int old = c <= left ? c : Math.Max(left, c - gap);
                Same("Expansion", source.AsSpan((r * width + old) * channels, channels),
                    storage.AsSpan((r * (width + gap) + c) * channels, channels));
            }
        }
        foreach (int channels in new[] {480, 960})
        {
            var input = Data(channels * 40 + 1).AsSpan(1);
            var weights = Data(channels * 60 * 3);
            var bias = Data(60);
            var expected = new float[60 * 40];
            var actual = new float[expected.Length + 1].AsSpan(1);
            cpu.Conv2D(input, [1,channels,1,40], weights, [60,channels,1,3], bias, expected,
                [1,60,1,40], [1,1], [0,1,0,1], [1,1], 1);
            Sequence.Run(input, weights, bias, actual, default);
            Same("Sequence", expected, actual);
        }
        {
            var input = Data(3 * 80 * 480 + 1).AsSpan(1);
            var expected = new float[40 * 480];
            var actual = new float[expected.Length + 1].AsSpan(1);
            for (int c = 0; c < 480; c++)
            for (int col = 0; col < 40; col++)
            {
                double sum = 0;
                for (int row = 0; row < 3; row++)
                for (int x = 0; x < 2; x++) sum += input[((row * 80 + col * 2 + x) * 480) + c];
                expected[c * 40 + col] = (float)(sum / 6);
            }
            FinalPool.Run(input, actual, default);
            Same("Pool", expected, actual);
        }
        {
            var input = Data(40 * 120 + 1).AsSpan(1);
            var weights = Data(120 * 6625);
            var bias = Data(6625);
            var expected = new float[40 * 6625];
            var actual = new float[expected.Length + 1].AsSpan(1);
            PackedLinear.Pack(weights, 120, 6625).Project(cpu, input, bias, expected);
            new Classifier(weights, bias, default).Compute(input, actual, default);
            Same("CTC including last class", expected, actual);
        }
        Console.WriteLine("PASS bitwise gated pointwise, depthwise, sequence, pool and 265,000 CTC logits.");
    }
}
#endif
