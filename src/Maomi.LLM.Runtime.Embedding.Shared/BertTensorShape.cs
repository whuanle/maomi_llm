namespace Maomi.LLM.Runtime.Models.Embedding;

internal static class BertTensorShape
{
    // The loader exposes contiguous dimensions first, opposite to the source specs.
    internal static bool Matches(IReadOnlyList<ulong> dimensions, ReadOnlySpan<int> shape)
    {
        if (dimensions.Count != shape.Length) return false;
        for (int i = 0; i < shape.Length; i++)
            if (dimensions[i] != (ulong)shape[shape.Length - i - 1]) return false;
        return true;
    }
}
