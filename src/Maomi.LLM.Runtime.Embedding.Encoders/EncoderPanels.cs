using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// Each frozen tensor can contain up to three projection slices (Q/K/V).
// Cache only the layers that fit the profile's existing constant reservation.
internal sealed class EncoderPanels
{
    private readonly AlignedPanels?[] _panels;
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

    internal EncoderRotary? GlobalRotary { get; }
    internal EncoderRotary? LocalRotary { get; }

    internal EncoderPanels(EncoderProfile profile)
    {
        var definition = profile.Definition;
        if (definition.Family is "nomic" or "granite")
        {
            int head = definition.HiddenSize / definition.Heads;
            GlobalRotary = new(head, definition.MaxTokens, definition.Family == "nomic" ? 1000 : 80000);
            if (definition.Family == "granite") LocalRotary = new(head, definition.MaxTokens, 10000);
        }
        _panels = new AlignedPanels[profile.Tensors.Count * 3];
        _eligible = new bool[profile.Tensors.Count];
        foreach (var layer in profile.Layers)
        {
            _eligible[layer.Query.Weight] = _eligible[layer.Key.Weight] =
                _eligible[layer.Value.Weight] = _eligible[layer.Output.Weight] = true;
            _eligible[layer.Up.Weight] = true;
            // MPNet and Nomic add 108 MiB here (324 MiB total).
            _eligible[layer.Down.Weight] = true;
        }
        // Each Nomic gate costs 9 MiB. Leave 15 MiB of the 384 MiB
        // reservation for tokenizer, rotary tables and array overhead.
        if (definition.Family == "nomic")
            for (int i = 0; i < 5; i++)
                _eligible[profile.Layers[i].Gate.Weight] = true;
    }

    internal bool Eligible(int slot) => _eligible[slot];

    internal ReadOnlySpan<float> Get(int slot, int offset, int width, bool bf,
        ReadOnlySpan<byte> bytes, CancellationToken ct, EncoderProjection projection)
    {
        int count = bytes.Length / (bf ? 2 : 4);
        // Fused Q/K/V and Wi slots are addressed by equal-size, aligned slices.
        if (width <= 0 || count == 0 || count % (16 * width) != 0 || offset < 0 ||
            offset % (count / width) != 0 || offset / (count / width) >= 3)
            throw new ArgumentException("Invalid encoder panel slice.");
        int index = slot * 3 + offset / (count / width);
        if (Volatile.Read(ref _panels[index]) is { } existing) return existing.Values.Span;
        while (!Monitor.TryEnter(_gate, 2)) ct.ThrowIfCancellationRequested();
        try
        {
            ct.ThrowIfCancellationRequested();
            if (_panels[index] is { } ready) return ready.Values.Span;
            var panels = new AlignedPanels(count);
            var result = panels.Values.Span;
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
            else BertPanelPacker.Pack(projection.Packer, MemoryMarshal.Cast<byte, float>(bytes), result, width, ct);
            ct.ThrowIfCancellationRequested();
            Volatile.Write(ref _panels[index], panels);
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
