using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal sealed class RecognitionSource() : PaddleSource("pp_ocrv6_tiny_rec",
    "5dfc1ba61433d2f0bcedd7ac08628c18bd6443dbd81a2205b885cc4eaaece8a4")
{
    internal override IReadOnlyList<string> Aliases { get; } = Array.AsReadOnly(new[] { "ppocrv6" });

    internal override string Verify(ModelValidationContext context, CancellationToken ct)
    {
        if (context.Document.FileFormat == ModelFileFormat.Safetensors)
        {
            context.VerifyCompanion(new("config.json", 788, "d8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969"), ct);
            context.VerifyFileSha256("cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7", ct);
            return "ppocrv6.tiny.rec.safetensors";
        }
        bool half = context.Document.Tensors.Any(t => t.Type == 1);
        context.VerifyFileSha256(half
            ? "5520122d9ba917a22895c48a2beeec96ff4f7b7ccb61a40ad4c711be018beb59"
            : "68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04", ct);
        return half ? "ppocrv6.tiny.rec.gguf.f16" : "ppocrv6.tiny.rec.gguf.f32";
    }

    internal override void Bind(PaddleWeights w)
    {
        const string encoder = "model.backbone.encoder";
        Conv(encoder + ".convolution.conv1", "rec.bb.stem.conv1.conv");
        Conv(encoder + ".convolution.conv2", "rec.bb.stem.conv2.conv", true);
        int[] depths = [1, 1, 3, 4];
        for (int stage = 0; stage < depths.Length; stage++)
        for (int block = 0; block < depths[stage]; block++)
        {
            string source = $"{encoder}.blocks.{stage}.blocks.{block}";
            string community = $"rec.bb.blk.{stage}.b.{block}";
            Conv(source + ".token_conv", community + ".dw");
            if ((stage, block) is (0, 0) or (2, 1) or (3, 1))
            {
                Conv(source + ".token_squeeze_excitation.convolutions.0", community + ".se1");
                Conv(source + ".token_squeeze_excitation.convolutions.2", community + ".se2");
            }
            Conv(source + ".channel_conv1", community + ".cm1");
            Conv(source + ".channel_conv2", community + ".cm2", true);
        }
        w.Set("helper.constant.0", [MathF.Sqrt(2)]);
        w.Set("helper.constant.2", [1]);
        string head = w.IsGguf ? "rec.head" : "head";
        for (int i = 1; i <= 2; i++)
        {
            w.Conv(w.Take($"{head}.conv{i}.weight"));
            var (scale, bias) = w.Normalize($"{head}.norm{i}");
            string norm = i == 1 ? "bench_97" : "bench_103";
            w.Set(norm + "a", scale);
            w.Set(norm + "b", bias);
            w.Linear(i - 1, $"{head}.fc{i}");
        }

        void Conv(string source, string gguf, bool afterGelu = false)
        {
            string prefix = w.IsGguf ? gguf : source;
            var (kernel, bias) = w.Has(prefix + ".weight")
                ? (w.Take(prefix + ".weight"), w.Take(prefix + ".bias")) : w.Fold(prefix);
            // The fixed graph moves GELU's factor of 1/2 into the following convolution.
            if (afterGelu)
                for (int i = 0; i < kernel.Length; i++) kernel[i] *= 0.5f;
            w.Conv(kernel, bias);
        }
    }
}
