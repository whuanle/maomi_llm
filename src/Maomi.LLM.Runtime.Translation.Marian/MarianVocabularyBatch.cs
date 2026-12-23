namespace Maomi.LLM.Runtime.Models.Translation.Marian;

// One bounded in-flight vocabulary projection per loaded model. An inference step either
// contributes columns using its own tensor borrow, consumes its own result or yields.
internal sealed class MarianVocabularyBatch
{
    internal const int Capacity = 8;
    internal const int HiddenSize = 512;
    internal const int Columns = 65001;
    internal const int Chunk = 1024;
    internal const int Pending = -1;
    internal const int RetryIndividually = -2;

    // One logits tile, one input tile and room for queue entries, references and array headers.
    internal const ulong Reservation = 2112UL * 1024;
    internal const int RequestBytes = 2560;

    private readonly List<Request> _waiting = new(Capacity);
    private readonly Request?[] _owners = new Request[Capacity];
    private readonly float[] _inputs = new float[Capacity * HiddenSize];
    private readonly float[] _logits = new float[Capacity * Columns];
    private int _active, _participants, _cursor;
    private bool _failed, _publishing;
    internal int Rows { get; private set; }
    internal ReadOnlySpan<float> Inputs => _inputs.AsSpan(0, Rows * HiddenSize);

    internal sealed class Request(MarianVocabularyBatch owner) : IDisposable
    {
        internal MarianVocabularyBatch Owner => owner;
        internal readonly float[] Hidden = new float[HiddenSize];
        internal volatile int Result;
        private bool _closed;

        internal bool TrySubmit(ReadOnlySpan<float> hidden)
        {
            lock (owner._waiting)
            {
                if (owner._active < 2 || owner._waiting.Count == Capacity) return false;
                hidden.CopyTo(Hidden);
                Result = Pending;
                owner._waiting.Add(this);
                return true;
            }
        }

        public void Dispose()
        {
            lock (owner._waiting)
            {
                if (_closed) return;
                _closed = true;
                owner._active--;
                owner._waiting.Remove(this);
                // A claimed row was copied to the tile. Its late result can only reach this
                // request object, never a later request on the same session.
                Array.Clear(Hidden);
            }
        }
    }

    internal Request Open()
    {
        var request = new Request(this);
        lock (_waiting) _active++;
        return request;
    }

    internal bool TryJoin(Request request)
    {
        lock (_waiting)
        {
            if (request.Result != Pending || _publishing) return false;
            if (_participants == 0)
            {
                Rows = _waiting.Count;
                if (Rows == 0) return false;
                for (int row = 0; row < Rows; row++)
                {
                    var pending = _waiting[row];
                    _owners[row] = pending;
                    pending.Hidden.CopyTo(_inputs.AsSpan(row * HiddenSize, HiddenSize));
                }
                _waiting.Clear();
                _cursor = 0;
                _failed = false;
            }
            else if (Volatile.Read(ref _cursor) >= Columns) return false;
            _participants++;
            return true;
        }
    }

    internal int ClaimColumn() => Interlocked.Add(ref _cursor, Chunk) - Chunk;

    internal Span<float> Tile(int column, int width) => _logits.AsSpan(column * Rows, width * Rows);

    internal void Leave(bool success)
    {
        lock (_waiting)
        {
            _failed |= !success;
            if (--_participants != 0) return;
            _publishing = true;
        }
        // Keep the expensive scan outside the queue lock. The last participant is the
        // only writer until publishing finishes. Never expose a partially computed tile.
        try
        {
            for (int row = 0; row < Rows; row++)
                _owners[row]!.Result = _failed ? RetryIndividually : BestToken(row);
        }
        finally
        {
            Array.Clear(_owners, 0, Rows);
            Array.Clear(_inputs, 0, Rows * HiddenSize);
            Array.Clear(_logits, 0, Rows * Columns);
            lock (_waiting) _publishing = false;
        }
    }

    private int BestToken(int row)
    {
        int best = 0;
        float maximum = float.NegativeInfinity;
        // Scan in vocabulary order. Padding receives the usual finite check in Affine
        // but is excluded from greedy selection. Ties retain the first token.
        for (int column = 0; column < Columns - 1; column += Chunk)
        {
            int width = Math.Min(Chunk, Columns - column);
            var logits = Tile(column, width).Slice(row * width, Math.Min(width, Columns - 1 - column));
            for (int i = 0; i < logits.Length; i++)
            {
                if (logits[i] <= maximum) continue;
                maximum = logits[i];
                best = column + i;
            }
        }
        return best;
    }
}
