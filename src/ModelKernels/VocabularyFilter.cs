using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models;

// VNNI estimates only eliminate logits whose upper bound is strictly below
// an already evaluated FP32 logit. The selected score always uses mapped FP32.
internal sealed class VocabularyFilter
{
    internal static ulong StorageBytes(int hidden, int columns)
    {
#if NET10_0_OR_GREATER
        if (AvxVnni.IsSupported && Fma.IsSupported)
            return 4096UL + (ulong)((columns + 31) & ~31) * (ulong)(hidden + 20)
                + (ulong)hidden * (sizeof(float) + VocabularyBatch.Capacity);
#endif
        return 0;
    }

    internal static VocabularyFilter? Create(ModelLoadContext context, int slot, int? bias,
        int hidden, int columns, bool center, CancellationToken ct)
    {
#if NET10_0_OR_GREATER
        if (StorageBytes(hidden, columns) != 0)
        {
            var filter = new VocabularyFilter(slot, hidden, columns);
            if (bias.HasValue)
                context.WithTensorBytes(bias.Value, 0, columns * sizeof(float), static (data, f) =>
                    MemoryMarshal.Cast<byte, float>(data).CopyTo(f._bias), filter);
            context.WithTensorBytes(slot, 0, hidden * columns * sizeof(float), static (data, s) =>
                s.Filter.Pack(MemoryMarshal.Cast<byte, float>(data), s.Center, s.Token), (Filter: filter, Center: center, Token: ct));
            if (filter._valid) return filter;
        }
#endif
        return null;
    }

    internal bool TrySearch(InferenceContext context, VocabularyBatch batch, int count, CancellationToken ct)
    {
#if NET10_0_OR_GREATER
        if (!_ready) return false;
        context.WithTensorBytes(_slot, 0, _width * _columns * sizeof(float), static (data, s) =>
            s.Filter.Search(MemoryMarshal.Cast<byte, float>(data), s.Batch, s.Count, s.Token),
            (Filter: this, Batch: batch, Count: count, Token: ct));
        return true;
#else
        return false;
#endif
    }

#if NET10_0_OR_GREATER
    private readonly int _slot, _width, _columns;
    private readonly sbyte[] _codes;
    private readonly float[] _norm, _error, _scale, _bias;
    private readonly int[] _offset;
    private bool _valid;
    private readonly float[] _center;
    private readonly sbyte[] _activations;
    private readonly Estimate[] _estimates = new Estimate[VocabularyBatch.Capacity];
    private float _centerNorm;
    private bool _ready;

    private VocabularyFilter(int slot, int width, int columns)
    {
        _slot = slot;
        _width = width;
        _columns = columns;
        _center = new float[width];
        _activations = new sbyte[VocabularyBatch.Capacity * width];
        int padded = (columns + 31) & ~31;
        _codes = new sbyte[padded * width];
        _norm = new float[padded];
        _error = new float[padded];
        _scale = new float[padded];
        _bias = new float[padded];
        _offset = new int[padded];
    }

    private readonly record struct Estimate(float Scale, float Norm, float Error, float Shift = 0, float Margin = 0);

    private static Estimate Quantize(ReadOnlySpan<float> vector, Span<sbyte> codes, ReadOnlySpan<float> center = default)
    {
        float max = 1e-15f;
        for (int i = 0; i < vector.Length; i++)
            max = MathF.Max(max, MathF.Abs(vector[i] - (center.IsEmpty ? 0 : center[i])));
        if (!(max <= 65536)) return default;
        float scale = max / 127;
        double norm = 0, error = 0;
        for (int i = 0; i < vector.Length; i++)
        {
            double value = (double)vector[i] - (center.IsEmpty ? 0 : center[i]);
            norm += value * value;
            codes[i] = (sbyte)MathF.Round((float)value / scale);
            double delta = value - codes[i] * (double)scale;
            error += delta * delta;
        }
        return new(scale, (float)Math.Sqrt(norm), (float)Math.Sqrt(error));
    }

    private void Pack(ReadOnlySpan<float> weights, bool centerWeights, CancellationToken ct)
    {
        Span<sbyte> codes = stackalloc sbyte[_width];
        // SMALL-100 shares large offsets across vocabulary rows. Centering tightens
        // the residual bounds. The same offset is added back for every token.
        for (int sample = 0; centerWeights && sample < 256; sample++)
        {
            var row = weights.Slice((int)((long)sample * _columns / 256) * _width, _width);
            for (int i = 0; i < _width; i++) _center[i] += row[i] / 256;
        }
        var center = Quantize(_center, codes);
        if (center.Scale == 0) return;
        _centerNorm = center.Norm;
        for (int col = 0; col < _columns; col++)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var info = Quantize(weights.Slice(col * _width, _width), codes, _center);
            if (info.Scale == 0 || !(MathF.Abs(_bias[col]) <= 65536)) return;
            _norm[col] = info.Norm;
            _error[col] = info.Error;
            _scale[col] = info.Scale;
            int offset = (col & ~31) * _width + (col & 31) * 4;
            int sum = 0;
            for (int k = 0; k < _width; k += 4)
            {
                codes.Slice(k, 4).CopyTo(_codes.AsSpan(offset + k * 32, 4));
                sum += codes[k] + codes[k + 1] + codes[k + 2] + codes[k + 3];
            }
            _offset[col] = sum * 128;
        }
        _valid = true;
    }

    internal void Prepare(ReadOnlySpan<float> hidden)
    {
        _ready = false;
        for (int row = 0; row < hidden.Length / _width; row++)
        {
            var target = _activations.AsSpan(row * _width, _width);
            var input = hidden.Slice(row * _width, _width);
            var estimate = Quantize(input, target);
            if (estimate.Scale == 0) return;
            _estimates[row] = estimate with { Shift = Dot(input, _center), Margin = estimate.Norm * _centerNorm * 0.0001f };
            for (int k = 0; k < target.Length; k++) target[k] ^= -128;
        }
        _ready = true;
    }

    internal void Clear()
    {
        Array.Clear(_activations);
        Array.Clear(_estimates);
        _ready = false;
    }

    private void Search(ReadOnlySpan<float> weights, VocabularyBatch batch, int count, CancellationToken ct)
    {
        Span<float> best = stackalloc float[batch.Rows];
        Span<float> scores = stackalloc float[batch.Rows];
        Span<int> winners = stackalloc int[batch.Rows];
        best.Fill(float.NegativeInfinity);
        var words = MemoryMarshal.Cast<sbyte, int>(_activations.AsSpan());
        for (int start = batch.ClaimColumn(); start < count; start = batch.ClaimColumn())
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(start + VocabularyBatch.Chunk, count);
            scores.Fill(float.NegativeInfinity);
            winners.Clear();
            // Reuse each 16/32 KiB tile before advancing to the next weight block.
            for (int col = start; col < end; col += 32)
            for (int row = 0; row < batch.Rows; row++)
            {
                var activation = words.Slice(row * (_width / 4), _width / 4);
                uint mask = Candidates(col, activation, _estimates[row], best[row]);
                if (mask == 0) continue;
                var x = batch.Inputs.Slice(row * _width, _width);
                while (mask != 0)
                {
                    int token = col + System.Numerics.BitOperations.TrailingZeroCount(mask);
                    if (token >= end) break;
                    mask &= mask - 1;
                    float exact = Dot(x, weights.Slice(token * _width, _width)) + _bias[token];
                    if (exact > best[row])
                    {
                        scores[row] = best[row] = exact;
                        winners[row] = token;
                    }
                }
            }
            for (int row = 0; row < batch.Rows; row++)
                batch.Record(start, row, scores[row], winners[row]);
        }
    }

    private static float Dot(ReadOnlySpan<float> input, ReadOnlySpan<float> weights)
    {
        var sum = Vector256<float>.Zero;
        for (int k = 0; k < input.Length; k += 8)
            sum = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(input), (nuint)k),
                Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(weights), (nuint)k), sum);
        float value = 0;
        for (int i = 0; i < 8; i++) value += sum.GetElement(i);
        return value;
    }

    private uint Candidates(int col, ReadOnlySpan<int> activation, Estimate input, float best)
    {
        ref sbyte weights = ref _codes[col * _width];
        Vector256<int> a = default, b = default, c = default, d = default;
        for (int i = 0; i < activation.Length; i++)
        {
            var x = Vector256.Create(activation[i]).AsByte();
            nuint k = (nuint)i * 128;
            a = AvxVnni.MultiplyWideningAndAdd(a, x, Vector256.LoadUnsafe(ref weights, k));
            b = AvxVnni.MultiplyWideningAndAdd(b, x, Vector256.LoadUnsafe(ref weights, k + 32));
            c = AvxVnni.MultiplyWideningAndAdd(c, x, Vector256.LoadUnsafe(ref weights, k + 64));
            d = AvxVnni.MultiplyWideningAndAdd(d, x, Vector256.LoadUnsafe(ref weights, k + 96));
        }
        return Mask(col, a, input, best) | Mask(col + 8, b, input, best) << 8 |
            Mask(col + 16, c, input, best) << 16 | Mask(col + 24, d, input, best) << 24;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private uint Mask(int col, Vector256<int> sum, Estimate input, float best)
    {
        var dot = Vector256.ConvertToSingle(sum - Vector256.LoadUnsafe(ref _offset[col]));
        var scale = Vector256.LoadUnsafe(ref _scale[col]) * input.Scale;
        var bias = Vector256.LoadUnsafe(ref _bias[col]);
        var score = Fma.MultiplyAdd(dot, scale, bias) + Vector256.Create(input.Shift);
        // ||dx|| ||w|| + ||x + dx|| ||dw|| bounds the dot error.
        var error = Vector256.LoadUnsafe(ref _norm[col]) * (input.Error + 0.0001f * input.Norm)
            + Vector256.LoadUnsafe(ref _error[col]) * (input.Norm + input.Error)
            + Vector256.Abs(bias) * 0.0001f;
        var upper = score + error * 1.001f + Vector256.Create(input.Margin + 1e-20f);
        return Vector256.GreaterThanOrEqual(upper, Vector256.Create(best)).ExtractMostSignificantBits();
    }
#else
    internal void Prepare(ReadOnlySpan<float> hidden) { }
    internal void Clear() { }
#endif
}
