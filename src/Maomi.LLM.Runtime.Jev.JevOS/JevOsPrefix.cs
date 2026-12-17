using System.Buffers;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

// Owned by one composite operation. Only post-RoPE keys and values survive a
// yield. The first forward writes them and subsequent candidates only read.
internal sealed class JevOsPrefix : IDisposable
{
    private const int D = JevOsProfile.HeadWidth, Heads = JevOsProfile.KvHeads;
    private const int FloatsPerToken = JevOsProfile.Layers * 2 * Heads * D;
    // Tokenizer temporaries are dead before this allocation. Leave at least
    // 1 MiB of the existing 16 MiB operation allowance for other retained state.
    private const int MaxTokens = 15 * 1024 * 1024 / (FloatsPerToken * sizeof(float));
    // The next power-of-two pool bucket would be 16 MiB. Use exact storage
    // above 8 MiB so that rounding cannot displace the other operation state.
    private const int MaxPooledFloats = 8 * 1024 * 1024 / sizeof(float);
    private float[] _data;
    internal int Count { get; }
    internal bool Ready { get; private set; }

    private JevOsPrefix(int count)
    {
        Count = count;
        int length = count * FloatsPerToken;
        _data = length <= MaxPooledFloats
            ? ArrayPool<float>.Shared.Rent(length)
            : GC.AllocateUninitializedArray<float>(length);
    }

    internal static JevOsPrefix? Create(int[][] prompts)
    {
        if (prompts.Length < 2) return null;
        // Compare token IDs, since BPE may merge across the text boundary.
        // Keep at least one uncached row even for identical token sequences.
        int count = Math.Min(MaxTokens, prompts[0].Length - 1);
        for (int i = 1; i < prompts.Length && count > 0; i++)
        {
            count = Math.Min(count, prompts[i].Length - 1);
            if (count > 0)
                count = prompts[0].AsSpan(0, count).CommonPrefixLength(prompts[i]);
        }
        return count > 0 ? new JevOsPrefix(count) : null;
    }

    internal void Transfer(int layer, int rows, Span<float> keys, Span<float> values)
    {
        int width = Count * D;
        for (int head = 0; head < Heads; head++)
        {
            int start = (layer * Heads + head) * 2 * width;
            var savedKey = _data.AsSpan(start, width);
            var savedValue = _data.AsSpan(start + width, width);
            var key = keys.Slice(head * rows * D, width);
            var value = values.Slice(head * rows * D, width);
            if (Ready)
            {
                savedKey.CopyTo(key);
                savedValue.CopyTo(value);
            }
            else
            {
                key.CopyTo(savedKey);
                value.CopyTo(savedValue);
            }
        }
    }

    internal void CompleteFirstForward() => Ready = true;
    public void Dispose()
    {
        var data = _data;
        if (data.Length == 0) return;
        _data = [];
        if (Count * FloatsPerToken <= MaxPooledFloats)
            ArrayPool<float>.Shared.Return(data, clearArray: true);
        else
            Array.Clear(data);
    }
}
