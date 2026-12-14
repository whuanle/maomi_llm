namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

/// <summary>Immutable indices into the adapter's validated tensor table. No weight storage is copied.</summary>
internal sealed class M2M100Weights
{
    internal readonly record struct Pair(int Weight, int Bias);
    internal sealed record Attention(Pair Query, Pair Key, Pair Value, Pair Output, Pair Norm);
    internal sealed record Layer(Attention Self, Attention? Cross, Pair Fc1, Pair Fc2, Pair FeedForwardNorm);
    internal readonly int Shared;
    internal readonly Layer[] Encoder, Decoder;
    internal readonly Pair EncoderNorm, DecoderNorm;

    internal M2M100Weights(M2M100Profile profile)
    {
        Shared = profile.Slot("model.shared.weight");
        Encoder = Stack("model.encoder", M2M100Profile.EncoderLayers, false);
        Decoder = Stack("model.decoder", profile.DecoderLayers, true);
        EncoderNorm = Bind("model.encoder.layer_norm");
        DecoderNorm = Bind("model.decoder.layer_norm");

        Pair Bind(string name) => new(profile.Slot(name + ".weight"), profile.Slot(name + ".bias"));
        Attention BindAttention(string name) => new(Bind(name + ".q_proj"), Bind(name + ".k_proj"),
            Bind(name + ".v_proj"), Bind(name + ".out_proj"), Bind(name + "_layer_norm"));
        Layer[] Stack(string name, int count, bool cross)
        {
            var layers = new Layer[count];
            for (int i = 0; i < count; i++)
            {
                string prefix = $"{name}.layers.{i}.";
                layers[i] = new(BindAttention(prefix + "self_attn"), cross ? BindAttention(prefix + "encoder_attn") : null,
                    Bind(prefix + "fc1"), Bind(prefix + "fc2"), Bind(prefix + "final_layer_norm"));
            }
            return layers;
        }
    }
}
