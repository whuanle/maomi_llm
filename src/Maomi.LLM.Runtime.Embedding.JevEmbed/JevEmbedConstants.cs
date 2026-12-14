using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedConstants : LoadedModelConstants
{
    internal QwenTokenizer Tokenizer { get; }
    internal JevEmbedBuffers Buffers { get; }
    internal JevEmbedConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        byte[] bytes = new byte[profile.Spec.TokenizerBytes];
        context.WithTensorBytes(profile.Spec.TokenizerSlot, 0, bytes.Length, static (span, destination) => span.CopyTo(destination), bytes);
        Tokenizer = new(bytes, ct);
        try { Buffers = profile.Buffers; ct.ThrowIfCancellationRequested(); }
        catch { Tokenizer.Dispose(); throw; }
    }
    public override void Dispose() => Tokenizer.Dispose();
}
