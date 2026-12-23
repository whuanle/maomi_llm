using Maomi.LLM.Runtime.Execution;
using static Maomi.LLM.Runtime.Models.Translation.QingYi.Weights;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

internal sealed partial class Search
{
    internal sealed class Group
    {
        private static readonly QingYiTranslationOptions Options = new();
        private readonly Search[] _rows;
        private readonly int[] _ids, _positions;
        private readonly long[] _times;
        private readonly Transformer[] _owners;
        private readonly Beam[] _beams;
        private readonly float[] _allLogits;

        internal Group(Weights weights, CpuScheduler scheduler, int count)
        {
            _rows = Enumerable.Range(0, count).Select(_ => new Search(weights, new Linear.Workers(scheduler))).ToArray();
            _ids = new int[count];
            _times = new long[count];
            _positions = new int[count * 2];
            _owners = new Transformer[count * 2];
            _beams = new Beam[count * 2];
            _allLogits = new float[count * 2 * Vocabulary];
        }

        internal int Count => _rows.Length;
        internal bool Active(int lane) => _rows[lane]._active > 0;

        internal QingYiTranslationResult Single(string text, bool chinese, CancellationToken ct)
        {
            var search = _rows[0];
            return search.Run(search.Tokenizer.Encode(text, chinese, ct), new(), ct);
        }

        internal void Add(int lane, int id, long time, string text, bool chinese, CancellationToken ct)
        {
            _ids[lane] = id;
            _times[lane] = time;
            var row = _rows[lane];
            var input = row.Tokenizer.Encode(text, chinese, ct);
            row.Begin(input, ct);
        }

        internal bool Step(Action<int, long, QingYiTranslationResult> finish, CancellationToken ct)
        {
            int n = 0;
            foreach (var row in _rows)
                for (int beam = 0; beam < row._active; beam++)
                {
                    _positions[n] = row._step;
                    _owners[n] = row._model;
                    _beams[n++] = row._beams[beam];
                }
            if (n == 0) return false;
            _rows[0]._model.Step(_beams.AsSpan(0, n), 0, _allLogits, ct, _positions, _owners);
            int offset = 0;
            for (int lane = 0; lane < _rows.Length; lane++)
            {
                var row = _rows[lane];
                if (row._active == 0) continue;
                int count = row._active * Vocabulary;
                _allLogits.AsSpan(offset, count).CopyTo(row._logits);
                offset += count;
                var output = row.Advance(Options, ct);
                if (output is null) continue;
                row._active = 0;
                finish(_ids[lane], _times[lane], output);
            }
            return true;
        }
    }
}
