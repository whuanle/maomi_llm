using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// Each frozen tensor can contain up to three projection slices (Q/K/V).
// Cache only the layers that fit the profile's existing constant reservation.
internal sealed class EncoderPanels
{
    private readonly float[]?[] _panels;
    private readonly bool[] _eligible;
    private readonly object _gate = new();

    private float[]? _relativeBias;

    internal float[]? RelativeBias => Volatile.Read(ref _relativeBias);

    internal void EnsureBias(ReadOnlySpan<byte> data, int heads, int maxTokens)
    {
        lock (_gate)
        {
            if (_relativeBias is null)
                Volatile.Write(ref _relativeBias, EncoderAttention.ExpandBias(
                    MemoryMarshal.Cast<byte, float>(data), heads, maxTokens));
        }
    }

    internal EncoderPanels(EncoderProfile profile)
    {
        _panels = new float[profile.Tensors.Count * 3][];
        _eligible = new bool[profile.Tensors.Count];
        foreach (var layer in profile.Layers)
        {
            _eligible[layer.Query.Weight] = _eligible[layer.Key.Weight] =
                _eligible[layer.Value.Weight] = _eligible[layer.Output.Weight] = true;
            _eligible[layer.Up.Weight] = true;
            // MPNet and Nomic add 108 MiB here (324 MiB total).
            // Nomic's separate gate remains mapped, outside the panel cache.
            _eligible[layer.Down.Weight] = true;
        }
    }

    internal bool Eligible(int slot) => _eligible[slot];

    internal ReadOnlySpan<float> Get(int slot, int offset, int width, bool bf,
        ReadOnlySpan<byte> bytes, CancellationToken ct)
    {
        int count = bytes.Length / (bf ? 2 : 4);
        // Fused Q/K/V and Wi slots are addressed by equal-size, aligned slices.
        if (width <= 0 || count == 0 || count % (16 * width) != 0 || offset < 0 ||
            offset % (count / width) != 0 || offset / (count / width) >= 3)
            throw new ArgumentException("Invalid encoder panel slice.");
        int index = slot * 3 + offset / (count / width);
        if (Volatile.Read(ref _panels[index]) is { } existing) return existing;
        while (!Monitor.TryEnter(_gate, 2)) ct.ThrowIfCancellationRequested();
        try
        {
            ct.ThrowIfCancellationRequested();
            if (_panels[index] is { } ready) return ready;
            var result = GC.AllocateUninitializedArray<float>(count);
            if (bf)
            {
                var source = MemoryMarshal.Cast<byte, ushort>(bytes);
                for (int block = 0; block < count; block += 16 * width)
                {
                    ct.ThrowIfCancellationRequested();
                    for (int i = 0; i < width; i++)
                    for (int j = 0; j < 16; j++)
                        result[block + i * 16 + j] = BitConverter.Int32BitsToSingle(source[block + j * width + i] << 16);
                }
            }
            else PackedProjection.Pack(MemoryMarshal.Cast<byte, float>(bytes), result, width, ct);
            ct.ThrowIfCancellationRequested();
            Volatile.Write(ref _panels[index], result);
            return result;
        }
        finally { Monitor.Exit(_gate); }
    }

    internal void Clear()
    {
        Array.Clear(_panels);
        _relativeBias = null;
    }
}
