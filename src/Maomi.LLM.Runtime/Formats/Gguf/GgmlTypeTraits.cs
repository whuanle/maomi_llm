namespace Maomi.LLM.Runtime.Formats.Gguf;

// Layout knowledge does not imply a compute kernel or quantization-version compatibility.
public readonly record struct GgmlTypeTraits(uint BlockElements, uint BlockBytes)
{
    public static bool TryGet(uint type, out GgmlTypeTraits traits)
    {
        traits = type switch
        {
            0 => new(1, 4), 1 => new(1, 2), 24 => new(1, 1), 26 => new(1, 4),
            2 => new(32, 18), 6 => new(32, 22), 8 => new(32, 34),
            11 => new(256, 110), 12 => new(256, 144), 13 => new(256, 176),
            14 => new(256, 210), _ => default,
        };
        return traits.BlockElements != 0;
    }
}
