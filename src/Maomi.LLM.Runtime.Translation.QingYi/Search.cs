using System.Numerics;
using static Maomi.LLM.Runtime.Models.Translation.QingYi.Weights;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

internal sealed partial class Search(Weights weights, Linear.Workers? workers = null)
{
    internal Tokenizer Tokenizer => weights.Tokenizer;
    private const int Bos = 2, Eos = 3;
    private readonly Transformer _model = new(weights, workers);
    private readonly float[] _logits = new float[2 * Vocabulary];
    private readonly bool[] _seen = new bool[Vocabulary];
    private readonly Beam[] _beams = [new(), new()];
    private readonly int[] _finished = new int[MaxTarget];

    internal sealed class Beam
    {
        public readonly int[] Tokens = new int[MaxTarget + 1];
        public readonly float[][] Cache = [new float[MaxTarget * 2 * Width], new float[MaxTarget * 2 * Width]];
        public float Score;

        public void CopyTo(Beam other, int count)
        {
            Tokens.AsSpan(0, count).CopyTo(other.Tokens);
            for (int i = 0; i < Cache.Length; ++i)
                Cache[i].AsSpan(0, count * 2 * Width).CopyTo(other.Cache[i]);
        }
    }

    private readonly record struct Candidate(int Parent, int Id, float Score);

    private void Expand(int index, int step, int width, Span<Candidate> top, CancellationToken ct)
    {
        var beam = _beams[index];
        var logits = _logits.AsSpan(index * Vocabulary, Vocabulary);
        ct.ThrowIfCancellationRequested();
        Array.Clear(_seen);
        for (int i = 1; i <= step; i++)
        {
            int id = beam.Tokens[i];
            if (_seen[id]) continue;
            _seen[id] = true;
            logits[id] = logits[id] < 0 ? logits[id] * 1.05f : logits[id] / 1.05f;
        }
        // Do not allow a previously generated four-token sequence to recur.
        if (step >= 4)
        {
            var suffix = beam.Tokens.AsSpan(step - 2, 3);
            for (int i = 1; i <= step - 3; i++)
                if (suffix.SequenceEqual(beam.Tokens.AsSpan(i, 3)))
                    logits[beam.Tokens[i + 3]] = float.NegativeInfinity;
        }
        if (step == 0) logits[Eos] = float.NegativeInfinity;

        float offset = 0;
        if (width == 2)
        {
            float max = float.NegativeInfinity;
            var maxima = new Vector<float>(max);
            foreach (var values in System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(logits))
                maxima = Vector.Max(maxima, values);
            for (int i = 0; i < Vector<float>.Count; i++) max = MathF.Max(max, maxima[i]);
            double sum = 0;
            foreach (float v in logits) sum += MathF.Exp(v - max);
            offset = beam.Score - max - (float)Math.Log(sum);
        }
        // Skip a vector only after the rounded offset addition. Visit eligible
        // tokens in ascending ID order to preserve ties, including ties across parents.
        var delta = new Vector<float>(offset);
        for (int first = 0; first < Vocabulary; first += Vector<float>.Count)
        {
            var scores = new Vector<float>(logits.Slice(first)) + delta;
            if (!Vector.GreaterThanAny(scores, new Vector<float>(top[^1].Score))) continue;
            for (int lane = 0; lane < Vector<float>.Count; lane++)
            {
                float score = scores[lane];
                if (score <= top[^1].Score) continue;
                int j = top.Length - 1;
                while (j > 0 && score > top[j - 1].Score)
                {
                    top[j] = top[j - 1];
                    j--;
                }
                top[j] = new(index, first + lane, score);
            }
        }
    }

    private int _sourceLength, _active, _step, _finishedCount, _completed;
    private float _best;

    private void Begin(int[] source, CancellationToken ct)
    {
        _model.Encode(source, ct);
        _sourceLength = source.Length;
        _beams[0].Tokens[0] = Bos;
        _beams[0].Score = 0;
        _best = float.NegativeInfinity;
        _step = _finishedCount = _completed = 0;
        _active = 1;
    }

    internal QingYiTranslationResult Run(int[] source, QingYiTranslationOptions options, CancellationToken ct)
    {
        Begin(source, ct);
        while (true)
        {
            _model.Step(_beams.AsSpan(0, _active), _step, _logits, ct);
            var output = Advance(options, ct);
            if (output is not null) return output;
        }
    }

    private QingYiTranslationResult? Advance(QingYiTranslationOptions options, CancellationToken ct)
    {
        int width = options.BeamSize;
        int step = _step++;
        Span<Candidate> top = stackalloc Candidate[width * 2];
        Span<Candidate> live = stackalloc Candidate[2];
        top.Fill(new(0, 0, float.NegativeInfinity));
        for (int b = 0; b < _active; b++) Expand(b, step, width, top, ct);
        int count = 0;
        for (int i = 0; i < top.Length && count < width; i++)
        {
            var candidate = top[i];
            if (candidate.Id != Eos) { live[count++] = candidate; continue; }
            if (i >= width) continue;
            _completed++;
            // Include EOS in the length penalty, as in the reference run with return_end_token.
            float score = candidate.Score / (step + 1);
            if (score <= _best) continue;
            _best = score;
            _finishedCount = step;
            _beams[candidate.Parent].Tokens.AsSpan(1, step).CopyTo(_finished);
        }
        if (step + 1 == options.MaxNewTokens ? top[0].Id == Eos : _completed >= width)
            return Result(_finished.AsSpan(0, _finishedCount), false);

        // A fork duplicates only the populated self KV prefix. Cross KV is immutable and shared.
        if (width == 2)
        {
            if (live[0].Parent == live[1].Parent)
                _beams[live[0].Parent].CopyTo(_beams[1 - live[0].Parent], step + 1);
            else if (live[0].Parent == 1)
                (_beams[0], _beams[1]) = (_beams[1], _beams[0]);
        }
        for (int i = 0; i < width; i++)
        {
            _beams[i].Tokens[step + 1] = live[i].Id;
            _beams[i].Score = live[i].Score;
        }
        _active = width;
        if (_step < options.MaxNewTokens) return null;
        if (_finishedCount > 0 && _best > _beams[0].Score / options.MaxNewTokens)
            return Result(_finished.AsSpan(0, _finishedCount), false);
        return Result(_beams[0].Tokens.AsSpan(1, options.MaxNewTokens), true);

        QingYiTranslationResult Result(ReadOnlySpan<int> ids, bool limit) =>
            new(weights.Tokenizer.Decode(ids), _sourceLength, ids.Length, limit);
    }
}
