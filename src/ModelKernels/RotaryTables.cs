namespace Maomi.LLM.Runtime.Models;

// The frequencies and amplitude belong to the adapter (including any model-specific scaling).
// The table is built once per admitted model, never per token or per session.
internal static class RotaryTables
{
    internal static (float[] Cos, float[] Sin) Create(int rows, ReadOnlySpan<float> frequencies,
        CancellationToken ct, float amplitude = 1f)
    {
        int half = frequencies.Length, width = checked(2 * half);
        var cos = new float[checked(rows * width)];
        var sin = new float[cos.Length];
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested();
            for (int j = 0; j < half; j++)
            {
                int index = row * width + j;
                var (s, c) = MathF.SinCos(row * frequencies[j]);
                cos[index] = cos[index + half] = c * amplitude;
                sin[index] = sin[index + half] = s * amplitude;
            }
        }
        return (cos, sin);
    }
}
