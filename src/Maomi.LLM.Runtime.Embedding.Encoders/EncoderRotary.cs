using System.Runtime.Intrinsics;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// Frozen Granite and Nomic checkpoints use split halves and absolute row indices.
// Keep the scalar formula and rounding order, including separate multiplies.
internal sealed class EncoderRotary
{
    private readonly int _head;
    private readonly float[] _angles;

    internal EncoderRotary(int head, int maxTokens, float theta)
    {
        if (head is not (32 or 64)) throw new ArgumentOutOfRangeException(nameof(head));
        _head = head;
        _angles = new float[maxTokens * head];
        int half = head / 2;
        for (int d = 0; d < half; d++)
        {
            float inverse = 1 / MathF.Pow(theta, (float)(2 * d) / head);
            for (int row = 0; row < maxTokens; row++)
            {
                float angle = row * inverse;
                _angles[row * head + d] = MathF.Cos(angle);
                _angles[row * head + d + half] = MathF.Sin(angle);
            }
        }
    }

    internal void Apply(Span<float> values, int rows, int width, bool vector, CancellationToken ct)
    {
        int head = _head, half = head / 2;
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested();
            ReadOnlySpan<float> angles = _angles.AsSpan(row * head, head);
            var x = values.Slice(row * width, width);
            for (int d = 0; d < half; d += 8)
            {
                if (vector && Vector256.IsHardwareAccelerated)
                {
                    var c = Vector256.Create(angles[d..]);
                    var s = Vector256.Create(angles[(d + half)..]);
                    for (int p = d; p < width; p += head)
                    {
                        var left = Vector256.Create(x[p..]);
                        var right = Vector256.Create(x[(p + half)..]);
                        (left * c - right * s).CopyTo(x[p..]);
                        (right * c + left * s).CopyTo(x[(p + half)..]);
                    }
                }
                else
                {
                    for (int j = d; j < d + 8; j++)
                    for (int p = j; p < width; p += head)
                    {
                        float left = x[p], right = x[p + half];
                        x[p] = left * angles[j] - right * angles[j + half];
                        x[p + half] = right * angles[j] + left * angles[j + half];
                    }
                }
            }
        }
    }
}
