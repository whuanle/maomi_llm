namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Slot metadata only. BF16 or GGUF weight storage stays in the Core model mapping.</summary>
internal sealed class PlamoWeights
{
    internal readonly int Embedding, FinalNorm, Head;
    internal readonly Layer[] Layers = new Layer[PlamoProfile.Layers];
    internal readonly record struct Layer(int PreMixer, int PostMixer, int PreMlp, int PostMlp,
        int Qkv, int QNorm, int KNorm, int Output, int GateUp, int Down);
    internal PlamoWeights(PlamoProfile profile)
    {
        Embedding = profile.Slot("model.embed_tokens.weight");
        FinalNorm = profile.Slot("model.norm.weight"); Head = profile.Slot("lm_head.weight");
        for (int i = 0; i < Layers.Length; i++)
        {
            int Slot(string suffix) => profile.Slot($"model.layers.layers.{i}.{suffix}.weight");
            Layers[i] = new(Slot("pre_mixer_norm"), Slot("post_mixer_norm"), Slot("pre_mlp_norm"), Slot("post_mlp_norm"),
                Slot("mixer.qkv_proj"), Slot("mixer.q_norm"), Slot("mixer.k_norm"), Slot("mixer.o_proj"),
                Slot("mlp.gate_up_proj"), Slot("mlp.down_proj"));
        }
    }
}
