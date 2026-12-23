using static Maomi.LLM.Runtime.Models.Translation.QingYi.Weights;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

internal sealed partial class Search
{
    // A pair shares weight reads and projection scratch. Source KV, beam pruning and
    // positions belong to each sentence. Refill a free lane at the next token step.
    internal sealed class Pair(Search first, Search second)
    {
        private readonly Search[] _lanes = [first, second];
        private readonly int[] _indices = new int[2];
        private readonly int[] _positions = new int[4];
        private readonly Transformer[] _owners = new Transformer[4];
        private readonly Beam[] _rows = new Beam[4];
        private readonly float[] _scores = new float[4 * Vocabulary];

        internal void Run(string[] inputs, bool toChinese, QingYiTranslationOptions options,
            QingYiTranslationResult[] output, CancellationToken ct)
        {
            Array.Fill(_indices, -1);
            int next = 0;
            while (true)
            {
                ct.ThrowIfCancellationRequested();
                int count = 0;
                for (int i = 0; i < _lanes.Length; i++)
                {
                    var lane = _lanes[i];
                    if (_indices[i] < 0)
                    {
                        if (next == inputs.Length) continue;
                        lane.Begin(lane.Tokenizer.Encode(inputs[next], toChinese, ct), ct);
                        _indices[i] = next++;
                    }
                    for (int b = 0; b < lane._active; b++)
                    {
                        _positions[count] = lane._step;
                        _owners[count] = lane._model;
                        _rows[count++] = lane._beams[b];
                    }
                }
                if (count == 0) return;
                _lanes[0]._model.Step(_rows.AsSpan(0, count), 0, _scores, ct, _positions, _owners);
                int offset = 0;
                for (int i = 0; i < _lanes.Length; i++)
                {
                    if (_indices[i] < 0) continue;
                    var lane = _lanes[i];
                    int size = lane._active * Vocabulary;
                    _scores.AsSpan(offset, size).CopyTo(lane._logits);
                    offset += size;
                    var result = lane.Advance(options, ct);
                    if (result is null) continue;
                    output[_indices[i]] = result;
                    _indices[i] = -1;
                }
            }
        }
    }

    internal Pair? Batch { get; private set; }

    internal void EnableBatch() => Batch = new Pair(this, new Search(weights, workers));
}
