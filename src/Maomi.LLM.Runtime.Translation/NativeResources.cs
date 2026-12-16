namespace Maomi.LLM.Runtime.Models.Translation;

// Compiled into each model assembly. Only fixed tokenizer rules and language data live here.
internal static class NativeResources
{
    internal static byte[] Read(string name)
    {
        using var stream = typeof(NativeResources).Assembly.GetManifestResourceStream($"Native.{name}.json")
            ?? throw new InvalidOperationException($"Missing tokenizer resource {name}.");
        byte[] bytes = new byte[checked((int)stream.Length)];
        stream.ReadExactly(bytes);
        return bytes;
    }
}
