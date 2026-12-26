using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedConstants : LoadedModelConstants
{
    internal QwenTokenizer Tokenizer { get; }
    internal float[]? Cos { get; }
    internal float[]? Sin { get; }
    internal JevEmbedBuffers Buffers { get; }
    internal byte[]?[]? Packed { get; }
    internal JevEmbedConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct)
    {
        byte[] bytes;
        if (profile.IsOriginal)
        {
            bytes = context.ReadCompanion(profile.Spec.TokenizerFile, ct);
            int half = profile.Spec.HeadWidth / 2;
            Span<float> frequencies = stackalloc float[half];
            for (int i = 0; i < half; i++) frequencies[i] = 1f / MathF.Pow(1_000_000f, (float)i / half);
            (Cos, Sin) = RotaryTables.Create(JevEmbedSpec.MaxTokens, frequencies, ct);
        }
        else
        {
            bytes = new byte[profile.Spec.TokenizerBytes];
            context.WithTensorBytes(profile.Spec.TokenizerSlot, 0, bytes.Length, static (span, destination) => span.CopyTo(destination), bytes);
        }
        if (profile.Int8) Packed = JevInt8Projection.Prepare(profile, context, ct);
        Tokenizer = new(bytes, ct);
        try { Buffers = profile.Buffers; ct.ThrowIfCancellationRequested(); }
        catch { Tokenizer.Dispose(); throw; }
    }
    public override void Dispose()
    {
        // A disposed model or lease can still hold this constants object.
        if (Packed is { } panels) Array.Clear(panels);
        Tokenizer.Dispose();
    }
}
