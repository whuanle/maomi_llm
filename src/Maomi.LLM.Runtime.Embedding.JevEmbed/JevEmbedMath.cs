namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// Model-specific primitives; no Core API or generic-kernel changes.
internal static class JevEmbedMath
{
    internal static void RmsNorm(ReadOnlySpan<float> input, ReadOnlySpan<float> weight, Span<float> output, int rows, int width, CancellationToken ct)
    {
        if (input.Length != rows * width || output.Length != input.Length || weight.Length != width) throw new ArgumentException("RMS shape mismatch.");
        for (int r = 0; r < rows; r++)
        {
            ct.ThrowIfCancellationRequested(); double sum = 0;
            for (int d = 0; d < width; d++) { float x = input[r * width + d]; sum += x * x; }
            float mean = (float)(sum / width), scale = 1f / MathF.Sqrt(mean + 1e-6f);
            for (int d = 0; d < width; d++) output[r * width + d] = (input[r * width + d] * scale) * weight[d];
        }
    }
    internal static void Heads(ReadOnlySpan<float> input, Span<float> output, int time, int heads, int width, bool merge, CancellationToken ct)
    {
        for (int h = 0; h < heads; h++) for (int t = 0; t < time; t++)
        {
            ct.ThrowIfCancellationRequested(); int native = (t * heads + h) * width, head = (h * time + t) * width;
            input.Slice(merge ? head : native, width).CopyTo(output.Slice(merge ? native : head, width));
        }
    }
    internal static void Rope(Span<float> heads, ReadOnlySpan<float> cos, ReadOnlySpan<float> sin, int time, int count, int width, CancellationToken ct)
    {
        for (int h = 0; h < count; h++) for (int t = 0; t < time; t++)
        {
            ct.ThrowIfCancellationRequested(); int start = (h * time + t) * width, position = t * width, half = width / 2;
            for (int d = 0; d < half; d++)
            {
                float a = heads[start + d], b = heads[start + half + d];
                heads[start + d] = a * cos[position + d] + -b * sin[position + d];
                heads[start + half + d] = b * cos[position + half + d] + a * sin[position + half + d];
            }
        }
    }
    internal static void GatedSilu(ReadOnlySpan<float> gate, ReadOnlySpan<float> up, Span<float> output, CancellationToken ct)
    {
        for (int i = 0; i < gate.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            float x = gate[i];
            float exp = MathF.Exp(x >= 0 ? -x : x);
            float sigmoid = x >= 0 ? 1f / (1f + exp) : exp / (1f + exp);
            output[i] = (x * sigmoid) * up[i];
        }
    }
    internal static int KvHead(int queryHead, int queryHeads, int kvHeads) => queryHead / (queryHeads / kvHeads);
    internal static void AddInPlace(Span<float> hidden, ReadOnlySpan<float> residual, CancellationToken ct)
    { for (int i = 0; i < hidden.Length; i++) { if ((i & 255) == 0) ct.ThrowIfCancellationRequested(); hidden[i] += residual[i]; } }
    internal static void Pool(ReadOnlySpan<float> hidden, Span<float> pooled, int time, int width, bool last, CancellationToken ct)
    {
        if (last) hidden.Slice((time - 1) * width, width).CopyTo(pooled);
        else for (int d = 0; d < width; d++) { ct.ThrowIfCancellationRequested(); double sum = 0; for (int t = 0; t < time; t++) sum += hidden[t * width + d]; pooled[d] = (float)(sum / time); }
        Normalize(pooled, ct); Normalize(pooled, ct);
    }
    private static void Normalize(Span<float> vector, CancellationToken ct)
    {
        double sum = 0; foreach (float x in vector) { if (!float.IsFinite(x)) throw new ArithmeticException("JevEmbed produced nonfinite hidden state."); sum += x * x; }
        float norm = Math.Max(MathF.Sqrt((float)sum), 1e-12f);
        for (int i = 0; i < vector.Length; i++) { ct.ThrowIfCancellationRequested(); vector[i] /= norm; }
    }
}
