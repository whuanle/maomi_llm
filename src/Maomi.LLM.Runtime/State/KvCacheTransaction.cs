using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.State;

/// <summary>Append-only writer with per-layer contiguous coverage; disposal rolls back until committed.</summary>
public sealed class KvCacheTransaction : IDisposable
{
    private readonly KvCache _owner;
    private readonly int[] _keysEnd, _valuesEnd;
    private int _idsEnd;
    private bool _ended;
    internal readonly MemoryReservation Allowance;
    internal int ValidCount;

    internal KvCacheTransaction(KvCache owner, int baseTokenCount, MemoryReservation allowance)
    {
        _owner = owner; BaseTokenCount = ValidCount = _idsEnd = baseTokenCount; Allowance = allowance;
        _keysEnd = new int[owner.Layout.Layers]; _valuesEnd = new int[owner.Layout.Layers];
        Array.Fill(_keysEnd, baseTokenCount); Array.Fill(_valuesEnd, baseTokenCount);
    }
    public int BaseTokenCount { get; }
    public int ValidTokenCount { get { lock (_owner.Gate) return ValidCount; } }

    public void EnsureCapacity(int tokenCount)
    {
        lock (_owner.Gate) { Check(); _owner.EnsureCapacity(tokenCount); }
    }
    public void WriteKeys(int layer, int tokenOffset, ReadOnlySpan<byte> source) => Write(true, layer, tokenOffset, source);
    public void WriteValues(int layer, int tokenOffset, ReadOnlySpan<byte> source) => Write(false, layer, tokenOffset, source);
    public void ReadKeys(int layer, int tokenOffset, Span<byte> destination) => Read(true, layer, tokenOffset, destination);
    public void ReadValues(int layer, int tokenOffset, Span<byte> destination) => Read(false, layer, tokenOffset, destination);

    private void Write(bool keys, int layer, int offset, ReadOnlySpan<byte> source)
    {
        lock (_owner.Gate)
        {
            Check(); int count = ValidateBytes(layer, source.Length);
            int[] end = keys ? _keysEnd : _valuesEnd;
            ValidateAppend(offset, count, end[layer]);
            _owner.EnsureCapacity(offset + count); _owner.WriteBytes(keys, layer, offset, source);
            end[layer] = Math.Max(end[layer], offset + count);
        }
    }
    private void Read(bool keys, int layer, int offset, Span<byte> destination)
    {
        lock (_owner.Gate)
        {
            Check(); int count = ValidateBytes(layer, destination.Length);
            KvCache.ValidateRange(offset, count, (keys ? _keysEnd : _valuesEnd)[layer]);
            _owner.ReadBytes(keys, layer, offset, destination);
        }
    }
    private int ValidateBytes(int layer, int length)
    {
        if ((uint)layer >= (uint)_owner.Layout.Layers) throw new ArgumentOutOfRangeException(nameof(layer));
        long stride = _owner.Layout.BytesPerLayerToken;
        if (length % stride != 0) throw new ArgumentException("KV byte length must contain complete layer tokens.");
        return (int)(length / stride);
    }
    private void ValidateAppend(int offset, int count, int end)
    {
        KvCache.ValidateRange(offset, count, _owner.Layout.MaxTokens);
        if (offset < BaseTokenCount || offset > end)
            throw new ArgumentOutOfRangeException(nameof(offset), "Writes must append contiguously or rewrite the uncommitted suffix.");
    }
    public void WriteTokenIds(int offset, ReadOnlySpan<int> source)
    {
        lock (_owner.Gate)
        {
            Check(); ValidateAppend(offset, source.Length, _idsEnd);
            _owner.EnsureCapacity(offset + source.Length); _owner.WriteIds(offset, source);
            _idsEnd = Math.Max(_idsEnd, offset + source.Length);
        }
    }
    public void ReadTokenIds(int offset, Span<int> destination)
    {
        lock (_owner.Gate) { Check(); KvCache.ValidateRange(offset, destination.Length, _idsEnd); _owner.CopyIds(offset, destination); }
    }
    public void AdvanceTo(int tokenCount)
    {
        lock (_owner.Gate)
        {
            Check(); KvCache.ValidateRange(0, tokenCount, _owner.Layout.MaxTokens);
            if (tokenCount < ValidCount) throw new ArgumentOutOfRangeException(nameof(tokenCount), "Valid token count cannot move backwards.");
            if (_idsEnd < tokenCount) throw new InvalidOperationException("Token IDs do not cover the requested valid range.");
            for (int layer = 0; layer < _keysEnd.Length; layer++)
                if (_keysEnd[layer] < tokenCount || _valuesEnd[layer] < tokenCount)
                    throw new InvalidOperationException($"Layer {layer} KV writes do not cover the requested valid range.");
            ValidCount = tokenCount;
        }
    }
    public void Commit()
    {
        lock (_owner.Gate)
        {
            ObjectDisposedException.ThrowIf(_ended, this);
            // Finish handles owner closure by rolling back and releasing both writer and owner reservations.
            _owner.Finish(this, true);
        }
    }
    public void Dispose() { lock (_owner.Gate) { if (!_ended) _owner.Finish(this, false); } }
    internal void End() { _ended = true; Allowance.Dispose(); }
    private void Check() { ObjectDisposedException.ThrowIf(_ended, this); _owner.CheckWriter(this); }
}
