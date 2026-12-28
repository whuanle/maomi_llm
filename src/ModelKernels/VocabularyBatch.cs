using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models;

// One bounded in-flight vocabulary projection per loaded model. An inference step either
// contributes columns using its own tensor borrow, consumes its own result or yields.
internal class VocabularyBatch(int hiddenSize, int columns, int selectableColumns)
{
    internal const int Capacity = 8;
    internal const int Chunk = 1024;
    internal const int Pending = -1;
    internal const int RetryIndividually = -2;

    private readonly int _hiddenSize = hiddenSize;

    private readonly List<Request> _waiting = new(Capacity);
    private readonly Request?[] _owners = new Request[Capacity];
    private readonly float[] _inputs = new float[Capacity * hiddenSize];
    private readonly record struct Winner(float Score, int Token);
    private readonly Winner[] _winners = new Winner[Capacity * ((columns + Chunk - 1) / Chunk)];

    internal static ulong StorageBytes(int hidden, int vocabulary) =>
        4096UL + Capacity * ((ulong)hidden * sizeof(float) + (ulong)((vocabulary + Chunk - 1) / Chunk) * 8);

    private VocabularyFilter? _filter;

    internal bool PrepareFilter(ModelLoadContext context, int slot, int? bias, bool center, CancellationToken ct,
        CpuScheduler? scheduler = null)
    {
        _filter = VocabularyFilter.Create(context, slot, bias, _hiddenSize, columns, center, ct, scheduler);
        return _filter is not null;
    }

    internal bool TryFilter(InferenceContext context, VocabularyFilter.Workers? workers, CancellationToken ct) =>
        _filter?.TrySearch(context, this, selectableColumns, HasBacklog(1) ? null : workers, ct) == true;

    internal void Record(int column, int row, float score, int token) =>
        _winners[column / Chunk * Rows + row] = new(score, token);

    private int _active, _participants, _cursor;
    private bool _failed, _publishing;
    internal int Rows { get; private set; }
    internal bool HasBacklog(int permits) => Volatile.Read(ref _active) > permits;
    internal ReadOnlySpan<float> Inputs => _inputs.AsSpan(0, Rows * _hiddenSize);

    internal sealed class Request(VocabularyBatch owner, VocabularyFilter.Workers? workers) : IDisposable
    {
        internal VocabularyBatch Owner => owner;
        internal VocabularyFilter.Workers? Workers => workers;
        internal float[] Hidden { get; private set; } = new float[owner._hiddenSize];
        internal volatile int Result;
        private bool _closed;

        internal bool TrySubmit(ReadOnlySpan<float> hidden)
        {
            lock (owner._waiting)
            {
                if ((owner._active < 2 && owner._filter is null) || owner._waiting.Count == Capacity) return false;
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
                Hidden = Array.Empty<float>();
            }
        }
    }

    internal Request Open(CpuScheduler? scheduler = null, int threads = 1)
    {
        var request = new Request(this, _filter is not null && scheduler is not null && threads > 1
            ? new VocabularyFilter.Workers(scheduler, threads) : null);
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
                    pending.Hidden.CopyTo(_inputs.AsSpan(row * _hiddenSize, _hiddenSize));
                }
                _waiting.Clear();
                _filter?.Prepare(Inputs);
                _cursor = 0;
                _failed = false;
            }
            else if (Volatile.Read(ref _cursor) >= columns) return false;
            _participants++;
            return true;
        }
    }

    internal int ClaimColumn() => Interlocked.Add(ref _cursor, Chunk) - Chunk;

    // Each participant reuses its own decoder scratch. A claimed column range
    // has one writer, even when ranges finish out of vocabulary order.
    internal void Reduce(int column, int width, ReadOnlySpan<float> logits)
    {
        int count = Math.Min(width, selectableColumns - column);
        int start = column / Chunk * Rows;
        for (int row = 0; row < Rows; row++)
        {
            var scores = logits.Slice(row * width, count);
            float maximum = float.NegativeInfinity;
            int i = 0;
            if (Vector256.IsHardwareAccelerated && count >= 8)
            {
                var best = Vector256.Create(maximum);
                var magnitude = Vector256<int>.Zero;
                ref float first = ref MemoryMarshal.GetReference(scores);
                for (; i <= count - 8; i += 8)
                {
                    var values = Vector256.LoadUnsafe(ref first, (nuint)i);
                    best = Vector256.Max(best, values);
                    // Integer magnitudes retain NaNs even if a later Max overwrites them.
                    magnitude = Vector256.Max(magnitude, Vector256.Abs(values).AsInt32());
                }
                if (Vector256.GreaterThanAny(magnitude, Vector256.Create(0x7f7fffff)))
                {
                    _winners[start + row] = new(default, RetryIndividually);
                    continue;
                }
                for (int lane = 0; lane < 8; lane++) maximum = MathF.Max(maximum, best.GetElement(lane));
            }
            for (; i < count; i++)
            {
                if (!float.IsFinite(scores[i])) break;
                maximum = MathF.Max(maximum, scores[i]);
            }
            _winners[start + row] = i == count
                ? new(maximum, column + scores.IndexOf(maximum))
                : new(default, RetryIndividually);
        }
    }

    internal void Leave(bool success)
    {
        lock (_waiting)
        {
            _failed |= !success;
            if (--_participants != 0) return;
            _publishing = true;
        }
        // Merge block winners outside the queue lock. The last participant is the
        // only writer until publishing finishes. Never expose a partially computed tile.
        try
        {
            for (int row = 0; row < Rows; row++)
                _owners[row]!.Result = _failed ? RetryIndividually : BestToken(row);
        }
        finally
        {
            Array.Clear(_owners, 0, Rows);
            _filter?.Clear();
            Array.Clear(_inputs, 0, Rows * _hiddenSize);
            Array.Clear(_winners, 0, Rows * ((columns + Chunk - 1) / Chunk));
            lock (_waiting) _publishing = false;
        }
    }

    private int BestToken(int row)
    {
        var best = new Winner(float.NegativeInfinity, 0);
        for (int column = 0; column < selectableColumns; column += Chunk)
        {
            var winner = _winners[column / Chunk * Rows + row];
            if (winner.Token == RetryIndividually) return RetryIndividually;
            if (winner.Score > best.Score) best = winner;
        }
        return best.Token;
    }
}
