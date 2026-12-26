using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// Closed audited specifications, never dimensions read from an arbitrary config.
internal sealed record JevEmbedSpec(string Architecture, string Profile, int Hidden, int Intermediate, int Layers,
    int QueryHeads, int KvHeads, int HeadWidth, int Vocabulary, bool Causal, int TokenizerBytes,
    string SourceHash, string ConfigHash, string CompactConfigHash, string TokenizerHash, string CosHash, string SinHash)
{
    internal const int MaxTokens = 1024;
    internal ModelCompanion TokenizerFile => new("tokenizer.json", TokenizerBytes, TokenizerHash);
    internal int QueryWidth => QueryHeads * HeadWidth;
    internal int KvWidth => KvHeads * HeadWidth;
    internal bool IsQwen3 => Causal;
    internal int LayerSlots => IsQwen3 ? 11 : 12;
    internal int Int8MatrixCount => (Layers - (Causal ? 1 : 0)) * 3;
    internal int Int8MatrixBytes => checked(Hidden * Intermediate / JevInt8Projection.Group * JevInt8Projection.Column);
    internal int Int8Slot(int index) => 2 + index / 3 * LayerSlots + 6 + index % 3;
    internal int LearnedCount => Layers * LayerSlots + 2;
    internal int TokenizerSlot => LearnedCount;
    internal int CosSlot => LearnedCount + 1;
    internal int SinSlot => LearnedCount + 2;
    internal static readonly JevEmbedSpec Qwen2 = new("maomijevqwen2", "maomi.jevembed-kalm-mini.f32.v1", 896, 4864, 24, 14, 2, 64, 151936, false, 11419304,
        "f2723301353e6fbba47c483f2fe8ddeec045b0f2dd53c149298736f9937b1ddc", "54a516551a8777900a696d21407c3cc838331727511ab868f6dddae4dd08d503",
        "6a10a9248e992618188f2b9245442962a5fd2b4a13c46ab09119c22e386721e9", "6f04735d1027b7a8f5118534307fd05e80e050b017b4b64e682f5a2100b57731",
        "e89ba644b85389b5f012ddff24dbe2f92c5326b49ba2a56dbcf7cfac9a2c82f5", "b0f23cadfdb79956a955b2aaa406261b5f70dcb15e504648782ca0c3d3407477");
    internal static readonly JevEmbedSpec Qwen3 = new("maomijevqwen3", "maomi.jevembed-qwen3-0.6b.f32.v1", 1024, 3072, 28, 16, 8, 128, 151669, true, 11423973,
        "d3e90fdeb21415b57f474d5ac24b9c9f557c538d54e28b651f8ce637c42f4032", "963a06472e5937e45dade2ec35abaa8daa1ce314293b2383c2af186afbce028b",
        "9218cc3cd42e9a010e1fc741d9f183db9bb3c382c29ee59d0376a6cfc82d2549", "5f45684bb3bd50e1eb753e6bc438efc14329c293af236ecd331667b46657a3cc",
        "e1209a7361ede945e32eda2a8eb42b7f132859f99f50d39291fd6863ac22cff3", "56655a2bf4458bf7e6e8d8cf2ef430352b14bac8be6b8498fcd368c63fa9c4cb");

    // Slot order belongs to this package; it is independent of file directory ordering.
    internal List<(string Name, int[] Shape)> TensorSpecs()
    {
        List<(string, int[])> result = [("embed_tokens.weight", [Vocabulary, Hidden]), ("norm.weight", [Hidden])];
        for (int l = 0; l < Layers; l++)
        {
            string p = $"layers.{l}.";
            result.Add((p + "input_layernorm.weight", [Hidden]));
            result.Add((p + "post_attention_layernorm.weight", [Hidden]));
            result.Add((p + "self_attn.q_proj.weight", [QueryWidth, Hidden]));
            result.Add((p + "self_attn.k_proj.weight", [KvWidth, Hidden]));
            result.Add((p + "self_attn.v_proj.weight", [KvWidth, Hidden]));
            result.Add((p + "self_attn.o_proj.weight", [Hidden, QueryWidth]));
            result.Add((p + "mlp.gate_proj.weight", [Intermediate, Hidden]));
            result.Add((p + "mlp.up_proj.weight", [Intermediate, Hidden]));
            result.Add((p + "mlp.down_proj.weight", [Hidden, Intermediate]));
            if (IsQwen3)
            {
                result.Add((p + "self_attn.q_norm.weight", [HeadWidth]));
                result.Add((p + "self_attn.k_norm.weight", [HeadWidth]));
            }
            else
            {
                result.Add((p + "self_attn.q_proj.bias", [QueryWidth]));
                result.Add((p + "self_attn.k_proj.bias", [KvWidth]));
                result.Add((p + "self_attn.v_proj.bias", [KvWidth]));
            }
        }
        result.Add(("maomi.tokenizer", [TokenizerBytes]));
        result.Add(("rope.cos", [MaxTokens, HeadWidth]));
        result.Add(("rope.sin", [MaxTokens, HeadWidth]));
        return result;
    }
}
