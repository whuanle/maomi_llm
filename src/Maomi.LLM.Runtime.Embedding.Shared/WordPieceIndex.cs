namespace Maomi.LLM.Runtime.Models.Embedding;

// Two ushort slots per token retain the original sorted int[] budget. Token zero
// ([PAD]) is checked separately so all 65536 possible ids fit with an empty slot.
internal sealed class WordPieceIndex
{
    private readonly ushort[] _slots;
    private readonly Func<int, string> _token;
    private readonly string _first;

    internal WordPieceIndex(int count, Func<int, string> token, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        _slots = new ushort[count * 2];
        _token = token;
        _first = token(0);
        for (int id = 1; id < count; id++)
        {
            if ((id & 255) == 0) ct.ThrowIfCancellationRequested();
            string word = token(id);
            int slot = Probe(word);
            if (_slots[slot] != 0 || word == _first)
                throw new EngineException(EngineError.InvalidModelSchema, "Duplicate WordPiece vocabulary token.", "tokenizer.ggml.tokens");
            _slots[slot] = checked((ushort)id);
        }
        ct.ThrowIfCancellationRequested();
    }

    internal int Find(ReadOnlySpan<char> candidate)
    {
        int id = _slots[Probe(candidate)];
        return id != 0 || candidate.SequenceEqual(_first) ? id : -1;
    }

    private int Probe(ReadOnlySpan<char> candidate)
    {
        int slot = (int)((uint)string.GetHashCode(candidate) % (uint)_slots.Length);
        while (_slots[slot] != 0 && !candidate.SequenceEqual(_token(_slots[slot])))
        {
            if (++slot == _slots.Length) slot = 0;
        }
        return slot;
    }
}
