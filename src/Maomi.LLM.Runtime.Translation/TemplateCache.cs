using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation;

// Owned by one loaded model. Only separately encoded, source-free template IDs
// are eligible. A BPE merge across the boundary disables reuse for that prompt.
internal sealed class TemplateCache(int layers, int kvWidth, int linearLayers = 0)
{
    private readonly TemplateSnapshot?[] _slots = new TemplateSnapshot[2];

    internal void Clear()
    {
        lock (_slots) Array.Clear(_slots);
    }

    internal TemplateSnapshot? Acquire(int[] template, ReadOnlySpan<int> prompt)
    {
        if (template.Length is < 1 or > 32 || prompt.Length <= template.Length ||
            !prompt.StartsWith(template)) return null;
        lock (_slots)
        {
            for (int i = 0; i < _slots.Length; i++)
            {
                var slot = _slots[i];
                if (slot is null)
                    slot = _slots[i] = new TemplateSnapshot((int[])template.Clone(), layers, kvWidth, linearLayers);
                if (slot.Ids.SequenceEqual(template)) return slot.TryAcquire() ? slot : null;
            }
        }
        return null;
    }
}

internal sealed class TemplateSnapshot(int[] ids, int layers, int kvWidth, int linearLayers)
{
    // A single writer fills the snapshot during an ordinary full prefill.
    // Racing callers compute normally. A failed writer can retry in place.
    private const int Empty = 0, Writing = 1, Ready = 2;
    private int _status;
    private byte[]? _kv;
    private float[]? _linear;
    internal ReadOnlySpan<int> Ids => ids;
    internal bool IsReady => Volatile.Read(ref _status) == Ready;

    internal bool TryAcquire() => IsReady || Interlocked.CompareExchange(ref _status, Writing, Empty) == Empty;

    internal void ReleaseWriter()
    {
        Interlocked.CompareExchange(ref _status, Empty, Writing);
    }

    internal int Restore(InferenceCache cache, int offset, CancellationToken ct)
    {
        if (!IsReady) return 0;
        int bytes = ids.Length * kvWidth * sizeof(float);
        cache.EnsureCapacity(offset + ids.Length);
        for (int layer = 0; layer < layers; layer++)
        {
            ct.ThrowIfCancellationRequested();
            cache.WriteKeys(layer, offset, _kv.AsSpan(2 * layer * bytes, bytes));
            cache.WriteValues(layer, offset, _kv.AsSpan((2 * layer + 1) * bytes, bytes));
        }
        cache.WriteTokenIds(offset, ids);
        cache.AdvanceTo(offset + ids.Length);
        return ids.Length;
    }

    internal void Publish(InferenceCache cache, int offset, CancellationToken ct)
    {
        int bytes = ids.Length * kvWidth * sizeof(float);
        _kv ??= new byte[2 * layers * bytes];
        for (int layer = 0; layer < layers; layer++)
        {
            ct.ThrowIfCancellationRequested();
            cache.ReadKeys(layer, offset, _kv.AsSpan(2 * layer * bytes, bytes));
            cache.ReadValues(layer, offset, _kv.AsSpan((2 * layer + 1) * bytes, bytes));
        }
        Volatile.Write(ref _status, Ready);
    }

    // IndexTranslate must retain the chunk-64 reduction boundaries. Replay
    // the projected prefix through convolution and chunk attention in the
    // request's own workspace instead of sharing a recurrent state.
    internal void TransferLinear(int layer, Span<float> qkv, Span<float> a, Span<float> beta)
    {
        int count = ids.Length * (6144 + 16 + 16);
        _linear ??= new float[linearLayers * count];
        var block = _linear.AsSpan(layer * count, count);
        Transfer(block[..(ids.Length * 6144)], qkv);
        Transfer(block.Slice(ids.Length * 6144, ids.Length * 16), a);
        Transfer(block[(ids.Length * (6144 + 16))..], beta);
    }

    private void Transfer(Span<float> saved, Span<float> projected)
    {
        if (IsReady) saved.CopyTo(projected);
        else projected[..saved.Length].CopyTo(saved);
    }
}
