using System.Numerics;
using static Maomi.LLM.Runtime.Models.Translation.QingYi.Weights;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

// Buffers belong to a single reusable translator. All active prefixes are rewritten for every call.
internal sealed class Transformer(Weights weights, Linear.Workers? workers = null)
{
    private void Project(Linear layer, float[] input, float[] output, int rows, CancellationToken ct)
    {
        if (workers?.TryProject(layer, input, output, rows, ct) != true)
            layer.Project(input, output, rows, ct);
    }

    private const int Head = 64;
    private readonly float[] _states = new float[MaxSource * Width];
    private readonly float[] _norm = new float[MaxSource * Width];
    private readonly float[] _context = new float[MaxSource * Width];
    private readonly float[] _scratch = new float[MaxSource * Hidden];
    private readonly float[][] _cross = [new float[MaxSource * 2 * Width], new float[MaxSource * 2 * Width]];
    private static readonly float[] PositionsTable = Positions();
    private int _sourceLength;

    private static float[] Positions()
    {
        var positions = new float[MaxSource * Width];
        const int half = Width / 2;
        for (int i = 0; i < half; i++)
        {
            float frequency = MathF.Exp(-i * (MathF.Log(10000) / (half - 1)));
            for (int row = 0; row < MaxSource; row++)
            {
                var (sin, cos) = MathF.SinCos((row + 1) * frequency);
                positions[row * Width + i] = sin;
                positions[row * Width + half + i] = cos;
            }
        }
        return positions;
    }

    private void Normalize(Norm layer, int rows)
    {
        for (int row = 0; row < rows; row++)
        {
            var input = _states.AsSpan(row * Width, Width);
            var output = _norm.AsSpan(row * Width, Width);
            float mean = 0, variance = 0;
            for (int i = 0; i < Width; ++i) mean += input[i];
            mean /= Width;
            for (int i = 0; i < Width; ++i)
            {
                float d = input[i] - mean;
                variance += d * d;
            }
            float inv = 1f / MathF.Sqrt(variance / Width + 1e-6f);
            for (int i = 0; i < Width; ++i)
                output[i] = (input[i] - mean) * inv * layer.Gamma[i] + layer.Beta[i];
        }
    }

    private void Residual(Linear layer, float[] input, int rows, CancellationToken ct)
    {
        Project(layer, input, _norm, rows, ct);
        for (int i = 0; i < rows * Width; ++i) _states[i] += _norm[i];
    }

    private void FeedForward(Layer layer, int rows, CancellationToken ct)
    {
        Normalize(layer.FfnNorm, rows);
        Project(layer.Up, _norm, _scratch, rows, ct);
        // GELU with the Abramowitz-Stegun 7.1.26 approximation to erf.
        for (int i = 0; i < rows * Hidden; ++i)
        {
            float x = _scratch[i];
            float a = MathF.Abs(x) * 0.7071067812f;
            float t = 1 / (1 + 0.3275911f * a);
            float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
            _scratch[i] = x * 0.5f * (1 + MathF.CopySign(1 - p * MathF.Exp(-a * a), x));
        }
        Residual(layer.Down, _scratch, rows, ct);
    }

    // Q, K and V are contiguous per head. Encoder K/V are views into the interleaved
    // QKV projection. Decoder self and cross K/V use interleaved pairs.
    private static void Attend(ReadOnlySpan<float> query, ReadOnlySpan<float> kv, int stride,
        int count, Span<float> output)
    {
        Span<float> scores = stackalloc float[MaxSource];
        int vector = Vector<float>.Count;
        for (int h = 0; h < Width; h += Head)
        {
            float max = float.NegativeInfinity;
            for (int t = 0; t < count; t++)
            {
                int k = t * stride + h;
                var dot = Vector<float>.Zero;
                for (int j = 0; j < Head; j += vector)
                    dot += new Vector<float>(query.Slice(h + j, vector)) * new Vector<float>(kv.Slice(k + j, vector));
                scores[t] = Vector.Sum(dot) * 0.125f;
                max = MathF.Max(max, scores[t]);
            }
            float sum = 0;
            for (int t = 0; t < count; t++)
            {
                scores[t] = MathF.Exp(scores[t] - max);
                sum += scores[t];
            }
            float inv = 1 / sum;
            for (int j = 0; j < Head; j += vector)
            {
                var acc = Vector<float>.Zero;
                for (int t = 0; t < count; t++)
                    acc += new Vector<float>(kv.Slice(t * stride + Width + h + j, vector)) * (scores[t] * inv);
                acc.CopyTo(output.Slice(h + j, vector));
            }
        }
    }

    internal void Encode(int[] ids, CancellationToken ct)
    {
        int n = _sourceLength = ids.Length;
        for (int i = 0; i < n; ++i)
            weights.Embedding.Embed(ids[i], PositionsTable.AsSpan(i * Width), _states.AsSpan(i * Width));

        foreach (var layer in weights.Encoder)
        {
            Normalize(layer.SelfNorm, n);
            Project(layer.Qkv, _norm, _scratch, n, ct);
            for (int i = 0; i < n; i++)
            {
                ct.ThrowIfCancellationRequested();
                Attend(_scratch.AsSpan(i * 3 * Width), _scratch.AsSpan(Width), 3 * Width, n, _context.AsSpan(i * Width));
            }
            Residual(layer.SelfOut, _context, n, ct);
            FeedForward(layer, n, ct);
        }
        Normalize(weights.EncoderNorm, n);
        for (int i = 0; i < weights.Decoder.Length; i++)
            Project(weights.Decoder[i].Cross!.Kv, _norm, _cross[i], n, ct);
    }

    // Both hypotheses share a single pass over each matrix, including the 48k output rows.
    internal void Step(ReadOnlySpan<Search.Beam> beams, int step, float[] logits, CancellationToken ct,
        ReadOnlySpan<int> positions = default, ReadOnlySpan<Transformer> sources = default)
    {
        int n = beams.Length;
        for (int b = 0; b < n; b++)
        {
            int position = positions.IsEmpty ? step : positions[b];
            weights.Embedding.Embed(beams[b].Tokens[position], PositionsTable.AsSpan(position * Width), _states.AsSpan(b * Width));
        }
        for (int i = 0; i < weights.Decoder.Length; i++)
        {
            var layer = weights.Decoder[i];
            Normalize(layer.SelfNorm, n);
            Project(layer.Qkv, _norm, _scratch, n, ct);
            for (int b = 0; b < n; b++)
            {
                var qkv = _scratch.AsSpan(b * 3 * Width, 3 * Width);
                var cache = beams[b].Cache[i];
                int position = positions.IsEmpty ? step : positions[b];
                qkv[Width..].CopyTo(cache.AsSpan(position * 2 * Width));
                Attend(qkv, cache, 2 * Width, position + 1, _context.AsSpan(b * Width));
            }
            Residual(layer.SelfOut, _context, n, ct);

            var cross = layer.Cross!;
            Normalize(cross.Norm, n);
            Project(cross.Query, _norm, _scratch, n, ct);
            for (int b = 0; b < n; b++)
            {
                var source = sources.IsEmpty ? this : sources[b];
                Attend(_scratch.AsSpan(b * Width), source._cross[i], 2 * Width, source._sourceLength, _context.AsSpan(b * Width));
            }
            Residual(cross.Output, _context, n, ct);
            FeedForward(layer, n, ct);
        }
        Normalize(weights.DecoderNorm, n);
        Project(weights.Embedding, _norm, logits, n, ct);
    }
}
