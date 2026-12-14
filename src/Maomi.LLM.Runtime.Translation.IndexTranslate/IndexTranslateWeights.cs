namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// Slot metadata only. All 320 neural tensors stay in the BF16 or GGUF mapping.
internal sealed class IndexTranslateWeights
{
    internal const int HiddenSize = 2048, FeedForwardSize = 6144, Layers = 24;
    internal readonly int Embedding, FinalNorm;
    internal readonly Layer[] Blocks = new Layer[Layers];
    internal IndexTranslateWeights(IndexTranslateProfile profile)
    {
        Embedding = profile.Slot("model.language_model.embed_tokens.weight");
        FinalNorm = profile.Slot("model.language_model.norm.weight");
        for (int i = 0; i < Layers; i++) Blocks[i] = new(profile, i);
    }
    internal sealed class Layer
    {
        internal readonly int InputNorm, PostNorm, Gate, Up, Down;
        internal readonly int Qkv, Z, A, B, Conv, ALog, DtBias, LinearNorm, Output;
        internal readonly int Q, K, V, QNorm, KNorm;
        internal Layer(IndexTranslateProfile profile, int index)
        {
            string prefix = $"model.language_model.layers.{index}.";
            int Slot(string name) => profile.Slot(prefix + name);
            InputNorm = Slot("input_layernorm.weight"); PostNorm = Slot("post_attention_layernorm.weight");
            Gate = Slot("mlp.gate_proj.weight"); Up = Slot("mlp.up_proj.weight"); Down = Slot("mlp.down_proj.weight");
            if (index % 4 == 3)
            {
                Q = Slot("self_attn.q_proj.weight"); K = Slot("self_attn.k_proj.weight"); V = Slot("self_attn.v_proj.weight");
                QNorm = Slot("self_attn.q_norm.weight"); KNorm = Slot("self_attn.k_norm.weight"); Output = Slot("self_attn.o_proj.weight");
            }
            else
            {
                Qkv = Slot("linear_attn.in_proj_qkv.weight"); Z = Slot("linear_attn.in_proj_z.weight");
                A = Slot("linear_attn.in_proj_a.weight"); B = Slot("linear_attn.in_proj_b.weight");
                Conv = Slot("linear_attn.conv1d.weight"); ALog = Slot("linear_attn.A_log"); DtBias = Slot("linear_attn.dt_bias");
                LinearNorm = Slot("linear_attn.norm.weight"); Output = Slot("linear_attn.out_proj.weight");
            }
        }
    }
}
