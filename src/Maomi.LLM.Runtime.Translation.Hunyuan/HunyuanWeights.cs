namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>Immutable slot metadata only; tensor storage and leases belong to Core.</summary>
internal sealed class HunyuanWeights
{
    internal readonly int Embedding, FinalNorm;
    internal readonly Layer[] Layers = new Layer[HunyuanProfile.Layers];
    internal readonly record struct Layer(int InputNorm, int Query, int Key, int Value, int QueryNorm,
        int KeyNorm, int Output, int PostNorm, int Gate, int Up, int Down);
    internal HunyuanWeights(HunyuanProfile profile)
    {
        Embedding = profile.Slot("model.embed_tokens.weight");
        FinalNorm = profile.Slot("model.norm.weight");
        for (int i = 0; i < Layers.Length; i++)
        {
            string prefix = $"model.layers.{i}.";
            int Slot(string name) => profile.Slot(prefix + name + ".weight");
            Layers[i] = new(Slot("input_layernorm"), Slot("self_attn.q_proj"), Slot("self_attn.k_proj"),
                Slot("self_attn.v_proj"), Slot("self_attn.query_layernorm"), Slot("self_attn.key_layernorm"),
                Slot("self_attn.o_proj"), Slot("post_attention_layernorm"), Slot("mlp.gate_proj"),
                Slot("mlp.up_proj"), Slot("mlp.down_proj"));
        }
    }
}
