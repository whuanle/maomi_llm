using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

internal sealed class RecognitionSource() : PaddleSource("pp_ocrv5_mobile_rec",
    "0e87d859848a1117574a26e671f4e7e0818948021004df2a06879ede9203bb05")
{
    internal override string Verify(ModelValidationContext context, CancellationToken ct)
    {
        context.VerifyCompanion(new("config.json", 1134, "e33ccc6f68b0e710bbc5116b38995d8430f4ead7f6e15e745325e844cfe463f4"), ct);
        context.VerifyFileSha256("0bce74901be5dc8aef6d62a09eef40e46d9687fe7b087b37639e80f5d80219a3", ct);
        return "ppocrv5.mobile.rec.safetensors";
    }

    internal override void Bind(PaddleWeights w)
    {
        const string encoder = "model.backbone.encoder";
        FoldConv(encoder + ".convolution");
        int affine = 0;
        int[] depths = [1, 2, 2, 5, 4];
        for (int stage = 0; stage < depths.Length; stage++)
        for (int block = 0; block < depths[stage]; block++)
        {
            string prefix = $"{encoder}.blocks.{stage}.layers.{block}";
            RepConv(w, prefix + ".depthwise_convolution", affine++, true);
            if (stage == 4 && block < 2)
                foreach (int index in new[] { 0, 2 })
                {
                    string se = $"{prefix}.squeeze_excitation_module.convolutions.{index}";
                    w.Conv(w.Take(se + ".weight"), w.Take(se + ".bias"));
                }
            RepConv(w, prefix + ".pointwise_convolution", affine++, false);
        }
        for (int i = 0; i < 5; i++) FoldConv($"head.encoder.conv_block.{i}");
        for (int i = 0; i < 2; i++)
        {
            string prefix = $"head.encoder.svtr_block.{i}";
            Norm(i * 4, prefix + ".layer_norm1");
            Norm(i * 4 + 2, prefix + ".layer_norm2");
            w.Linear(i * 4, prefix + ".self_attn.qkv");
            w.Linear(i * 4 + 1, prefix + ".self_attn.projection");
            w.Linear(i * 4 + 2, prefix + ".mlp.fc1");
            w.Linear(i * 4 + 3, prefix + ".mlp.fc2");
        }
        Norm(8, "head.encoder.norm");
        w.Linear(8, "head.head");
        w.Set("helper.constant.8", [2]);
        w.Set("helper.constant.7", [1e-5f]);
        w.Set("helper.constant.47", [1e-6f]);
        w.Set("auto.cast.37", [1 / MathF.Sqrt(15)]);

        void FoldConv(string name)
        {
            var (weight, bias) = w.Fold(name);
            w.Conv(weight, bias);
        }
        void Norm(int index, string name)
        {
            w.Set($"helper.reshape.{index}", w.Take(name + ".weight"));
            w.Set($"helper.reshape.{index + 1}", w.Take(name + ".bias"));
        }
    }

    // LCNetV3 sums four Conv+BN branches, an optional centered 1x1 and
    // a normalized skip. The first LAB scale can be folded into the result.
    private static void RepConv(PaddleWeights w, string prefix, int index, bool depthwise)
    {
        var (kernel, bias) = w.Fold(prefix + ".conv_symmetric.0");
        for (int branch = 1; branch < 4; branch++)
        {
            var (k, b) = w.Fold($"{prefix}.conv_symmetric.{branch}");
            for (int i = 0; i < kernel.Length; i++) kernel[i] += k[i];
            for (int i = 0; i < bias.Length; i++) bias[i] += b[i];
        }
        int stride = kernel.Length / bias.Length;
        if (depthwise)
        {
            var (k, b) = w.Fold(prefix + ".conv_small_symmetric");
            for (int i = 0; i < bias.Length; i++)
            {
                kernel[i * stride + stride / 2] += k[i];
                bias[i] += b[i];
            }
        }
        if (w.Has(prefix + ".identity.weight"))
        {
            var (k, b) = w.Normalize(prefix + ".identity");
            for (int i = 0; i < bias.Length; i++)
            {
                kernel[i * stride + (depthwise ? stride / 2 : i)] += k[i];
                bias[i] += b[i];
            }
        }
        float scale = w.Take(prefix + ".lab.scale")[0];
        for (int i = 0; i < kernel.Length; i++) kernel[i] *= scale;
        for (int i = 0; i < bias.Length; i++) bias[i] *= scale;
        w.Conv(kernel, bias);
        w.Set($"learnable_affine_block_{2 * index}.w_1", w.Take(prefix + ".lab.bias"));
        w.Set($"learnable_affine_block_{2 * index + 1}.w_0", w.Take(prefix + ".act.lab.scale"));
        w.Set($"learnable_affine_block_{2 * index + 1}.w_1", w.Take(prefix + ".act.lab.bias"));
    }
}
