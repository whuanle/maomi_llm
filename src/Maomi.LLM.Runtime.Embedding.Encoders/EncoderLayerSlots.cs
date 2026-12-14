namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

// Resolve the frozen schema once per profile. Slots belong to this model only.
// Fused QKV and Wi tensors share slots and use the original row offsets at execution.
internal readonly record struct EncoderWeights(int Weight, int Bias);
internal readonly record struct EncoderLayerSlots(
    EncoderWeights Query, EncoderWeights Key, EncoderWeights Value, EncoderWeights Output,
    EncoderWeights AttentionNorm, EncoderWeights Up, EncoderWeights Gate,
    EncoderWeights Down, EncoderWeights FeedForwardNorm)
{
    internal static EncoderLayerSlots Bind(EncoderProfile profile, int layer)
    {
        bool bert = profile.Definition.ModelType == "bert";
        bool mpnet = profile.Definition.Family == "mpnet";
        bool nomic = profile.Definition.Family == "nomic";
        string prefix = bert || mpnet ? $"encoder.layer.{layer}." :
            nomic ? $"encoder.layers.{layer}." : $"layers.{layer}.";
        EncoderWeights Resolve(string suffix) => profile.Resolve(prefix + suffix);
        if (bert || mpnet)
            return new(
                Resolve(bert ? "attention.self.query" : "attention.attn.q"),
                Resolve(bert ? "attention.self.key" : "attention.attn.k"),
                Resolve(bert ? "attention.self.value" : "attention.attn.v"),
                Resolve(bert ? "attention.output.dense" : "attention.attn.o"),
                Resolve(bert ? "attention.output.LayerNorm" : "attention.LayerNorm"),
                Resolve("intermediate.dense"), default, Resolve("output.dense"), Resolve("output.LayerNorm"));

        var qkv = Resolve("attn.Wqkv");
        if (nomic)
            return new(qkv, qkv, qkv, Resolve("attn.out_proj"), Resolve("norm1"),
                Resolve("mlp.fc12"), Resolve("mlp.fc11"), Resolve("mlp.fc2"), Resolve("norm2"));
        var wi = Resolve("mlp.Wi");
        return new(qkv, qkv, qkv, Resolve("attn.Wo"), layer == 0 ? default : Resolve("attn_norm"),
            wi, wi, Resolve("mlp.Wo"), Resolve("mlp_norm"));
    }
}
