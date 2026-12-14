using System.Runtime.Intrinsics;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Terminal probabilities and opted-in token attention can use their own
    // output as scratch. Exponentiate once, then normalize by a double sum.
    private static void OutputSoftmax(ReadOnlySpan<float> input, Span<float> output, int width, CancellationToken ct,
        Span<int> indices = default, Span<float> scores = default, bool skipBlank = false)
    {
        for (int start = 0; start < input.Length; start += width)
        {
            var x = input.Slice(start, width);
            var y = output.Slice(start, width);
            var maxima = Vector256.Create(float.MinValue);
            bool checkBlank = !indices.IsEmpty && skipBlank;
            int i = 0;
            if (checkBlank)
            {
                var head = Vector256.Create(x[..8]);
                if (!Vector256.LessThanOrEqualAll(Vector256.Abs(head), Vector256.Create(float.MaxValue)))
                    throw new ArgumentException("Non-finite Softmax input.");
                maxima = head.WithElement(0, float.MinValue);
                i = 8;
            }
            for (; i <= width - 8; i += 8)
            {
                if ((i & 2047) == 0) ct.ThrowIfCancellationRequested();
                var values = Vector256.Create(x.Slice(i, 8));
                if (!Vector256.LessThanOrEqualAll(Vector256.Abs(values), Vector256.Create(float.MaxValue)))
                    throw new ArgumentException("Non-finite Softmax input.");
                maxima = Vector256.Max(maxima, values);
            }
            float max = maxima[0];
            for (int j = 1; j < 8; j++) max = MathF.Max(max, maxima[j]);
            for (; i < width; i++)
            {
                if (!float.IsFinite(x[i])) throw new ArgumentException("Non-finite Softmax input.");
                max = MathF.Max(max, x[i]);
            }

            int row = start / width;
            // Only bypass normalization for a clear blank winner. Near ties
            // must be resolved with the same rounded probabilities as full Run.
            if (checkBlank && x[0] - max > 1e-4f)
            {
                indices[row] = 0;
                scores[row] = 0;
                continue;
            }
            if (checkBlank) max = MathF.Max(max, x[0]);
            var peak = Vector256.Create(max);
            var largest = Vector256<float>.Zero;
            var sums = Vector256<double>.Zero;
            for (i = 0; i <= width - 8; i += 8)
            {
                if ((i & 2047) == 0) ct.ThrowIfCancellationRequested();
                var v = Vector256.Exp(Vector256.Create(x.Slice(i, 8)) - peak);
                if (!indices.IsEmpty) largest = Vector256.Max(largest, v);
                v.CopyTo(y[i..]);
                sums += Vector256.WidenLower(v) + Vector256.WidenUpper(v);
            }
            double sum = Vector256.Sum(sums);
            int tail = i;
            for (; i < width; i++)
            {
                y[i] = MathF.Exp(x[i] - max);
                sum += y[i];
            }

            var scale = Vector256.Create((float)(1 / sum));
            if (!indices.IsEmpty)
            {
                // Vector and scalar exponential approximations can disagree even
                // at zero. Use the real maximum and resolve ties after rounding.
                float value = largest[0];
                for (int j = 1; j < 8; j++) value = MathF.Max(value, largest[j]);
                for (int j = tail; j < width; j++) value = MathF.Max(value, y[j]);
                float winner = value * scale[0];
                int best = 0;
                while (best <= width - 8 &&
                    Vector256.LessThanAll(Vector256.Create(y.Slice(best, 8)) * scale, Vector256.Create(winner)))
                {
                    if ((best & 2047) == 0) ct.ThrowIfCancellationRequested();
                    best += 8;
                }
                while (best < width - 1 && y[best] * scale[0] < winner) best++;
                indices[row] = best;
                scores[row] = skipBlank && best == 0 ? 0 : winner;
                continue;
            }
            for (i = 0; i <= width - 8; i += 8)
            {
                if ((i & 2047) == 0) ct.ThrowIfCancellationRequested();
                (Vector256.Create(y.Slice(i, 8)) * scale).CopyTo(y[i..]);
            }
            for (; i < width; i++) y[i] *= scale[0];
        }
    }
}
