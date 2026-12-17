using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Indra;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.QingYi;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

namespace Maomi.LLM.Web;

internal sealed record Adapter(string Task, Func<string, CancellationToken, object> Load, params string[] AdditionalTasks)
{
    public bool Supports(string task) => Task == task || AdditionalTasks.Contains(task);

    public static Adapter? Find(string id) => id switch
    {
        "bge-small-en-v1.5" or "bge-small-zh-v1.5" => new("embeddings", (p, t) => BgeEmbeddingRuntime.Load(p, null, t)),
        "all-mpnet-base-v2" => new("embeddings", (p, t) => MpNetEmbeddingRuntime.Load(p, null, t)),
        "e5-small-v2" => new("embeddings", (p, t) => E5EmbeddingRuntime.Load(p, null, t)),
        "gte-small" => new("embeddings", (p, t) => GteEmbeddingRuntime.Load(p, null, t)),
        "minilm-l6-v2" => new("embeddings", (p, t) => MiniLmEmbeddingRuntime.Load(p, null, t)),
        "granite-embedding-small-english-r2" => new("embeddings", (p, t) => GraniteEmbeddingRuntime.Load(p, null, t)),
        "jevembed-kalm-mini" or "jevembed-qwen3-0.6b" => new("embeddings", (p, t) => JevEmbedRuntime.Load(p, null, t)),
        "multilingual-e5-small" => new("embeddings", (p, t) => MultilingualE5EmbeddingRuntime.Load(p, null, t)),
        "nomic-embed-text-v1.5" => new("embeddings", (p, t) => NomicEmbeddingRuntime.Load(p, null, t)),
        "paraphrase-multilingual-MiniLM-L12-v2" => new("embeddings", (p, t) => MultilingualMiniLMEmbeddingRuntime.Load(p, null, t)),
        "qingyi-mt-140m" => new("translations", QingYiTranslationRuntime.Load),
        "index-translate-2b" => new("translations", IndexTranslateRuntime.Load),
        "hy-mt3-1.8b" => new("translations", HunyuanTranslationRuntime.Load),
        "plamo-3-translate-0.8b" => new("translations", PlamoTranslationRuntime.Load),
        "small100" => new("translations", M2M100TranslationRuntime.Load),
        "jevos-v4" or "jevos-v4-q4" => new("decisions", V4.JevOsRuntime.Load),
        "jevos-v5" => new("decisions", V5.JevOsRuntime.Load),
        "verdict-small" => new("classifications", VerdictSmallRuntime.Load),
        "watt-flash-0.1" => new("classifications", WattFlashRuntime.Load),
        "oxr-1.0" => new("ocr/document", OxrRuntime.Load),
        "indra-ocr" => new("ocr/document", IndraRuntime.Load, "ocr/line", "ocr/detect"),
        "pp-ocrv5-mobile-rec-safetensors" => new("ocr/line", PpOcrV5Runtime.Load),
        "pp-ocrv6-tiny-det-onnx" or "pp-ocrv6-small-det-onnx" =>
            new("ocr/detect", (p, t) => PpOcrV6Runtime.LoadDetector(p, cancellationToken: t)),
        "pp-ocrv6-tiny-rec-safetensors" or "pp-ocrv6-tiny-rec-gguf-f16" or "pp-ocrv6-tiny-rec-gguf-f32" or
        "pp-ocrv6-small-rec-onnx" or "pp-ocrv6-small-rec-safetensors" or "pp-ocrv6-small-rec-gguf-f16" or
        "pp-ocrv6-small-rec-gguf-f32" or "pp-ocrv6-medium-rec-onnx" or "pp-ocrv6-medium-rec-safetensors" or
        "pp-ocrv6-medium-rec-gguf-f16" or "pp-ocrv6-medium-rec-gguf-f32" => new("ocr/line", PpOcrV6Runtime.Load),
        _ => null
    };
}

public sealed record EmbedRequest(string Model, string Input);
public sealed record Embedding(string Model, float[] Vector);
public sealed record TranslateRequest(string Model, string Input, string Source, string Target);
public sealed record TextResult(string Text);
public sealed record ClassificationRequest(string Model, string Input, string[] Labels);
public sealed record Classification(string Label, double Confidence);
public sealed record DecisionRequest(string Model, string Evidence, string Question);
public sealed record Decision(bool Answer, double YesProbability);
public sealed record ImageRequest(string Model, byte[] Image);
public sealed record DocumentRequest(string Model, byte[] Image, int MaxNewTokens = 128);
public sealed record DocumentResult(string Text, string Termination);
public sealed record Line(string Text, float Confidence);

internal static class Inference
{
    private static string Required(string? value, int max = 8192) =>
        !string.IsNullOrWhiteSpace(value) && value.Length <= max ? value : throw new ArgumentException();

    private static OcrImage Decode(ImageRequest request, CancellationToken token) =>
        request.Image is { Length: > 0 and <= 4194304 } bytes
            ? OcrImage.Load(bytes, token) : throw new ArgumentException();

    public static void MapInference(this RouteGroupBuilder api)
    {
        api.MapPost("/embeddings", (EmbedRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "embeddings", ct, m =>
                new Embedding(request.Model, ((EmbeddingModel)m).Embed(Required(request.Input), ct).ToArray())))
            .Produces<Embedding>().WithSummary("生成文本向量");

        api.MapPost("/translations", (TranslateRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "translations", ct, m =>
            {
                string input = Required(request.Input), from = Required(request.Source, 32), to = Required(request.Target, 32);
                return new TextResult(m switch
                {
                    QingYiTranslator x => x.Translate(input, from, to, ct),
                    ModelHandle<M2M100TranslationSession> x => x.Translate(input, from, to, ct),
                    ModelHandle<HunyuanTranslationSession> x => x.Translate(input, from, to, ct),
                    ModelHandle<IndexTranslateTranslationSession> x => x.Translate(input, from, to, ct),
                    ModelHandle<PlamoTranslationSession> x => x.Translate(input, from, to, ct),
                    _ => throw new InvalidOperationException()
                });
            })).Produces<TextResult>().WithSummary("翻译文本，按模型传入源语言和目标语言代码");

        api.MapPost("/classifications", (ClassificationRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "classifications", ct, m =>
            {
                if (request.Labels is not { Length: >= 2 and <= 26 }) throw new ArgumentException();
                var options = request.Labels.Select(label => new DecisionOption(Required(label, 256))).ToArray();
                var result = ((DecisionModel)m).Choose(Required(request.Input), "Choose the best matching label.", options, ct);
                return new Classification(result.Label, result.Confidence);
            })).Produces<Classification>().WithSummary("从候选标签中选择分类");

        api.MapPost("/decisions", (DecisionRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "decisions", ct, m =>
            {
                string evidence = Required(request.Evidence), question = Required(request.Question);
                if (m is ModelHandle<V4.JevOsSession> v4)
                {
                    var result = V4.JevOsRuntime.Run(v4, evidence, question, ct);
                    return new Decision(result.Answer, result.YesProbability);
                }
                var answer = V5.JevOsRuntime.Run((ModelHandle<V5.JevOsSession>)m, evidence, question, ct);
                return new Decision(answer.Answer, answer.YesProbability);
            })).Produces<Decision>().WithSummary("根据证据回答是非问题");

        api.MapPost("/ocr/line", (ImageRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "ocr/line", ct, m =>
            {
                var line = ((IOcrRecognitionSession)m).Recognize(Decode(request, ct), ct);
                return new Line(line.Text, line.MeanConfidence);
            })).Produces<Line>().WithSummary("识别单行文字，image 为图片的 Base64 编码");

        api.MapPost("/ocr/detect", (ImageRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "ocr/detect", ct, m =>
            {
                var image = Decode(request, ct);
                if (m is IndraReader indra)
                    return indra.Detect(image.AsView(), ct)
                        .Select(b => new PpOcrV6Box(b.X, b.Y, b.Width, b.Height, b.Score)).ToArray();
                return ((PpOcrV6Detector)m).Detect(image.AsView(), ct).ToArray();
            }))
            .Produces<PpOcrV6Box[]>().WithSummary("检测文字区域，返回原图像素坐标");

        api.MapPost("/ocr/document", (DocumentRequest request, ModelService models, CancellationToken ct) =>
            models.RunAsync(request.Model, "ocr/document", ct, async m =>
            {
                if (m is OxrReader && request.MaxNewTokens is < 1 or > 256) throw new ArgumentException();
                var image = Decode(new ImageRequest(request.Model, request.Image), ct);
                if (m is IndraReader indra)
                {
                    var lines = indra.RecognizePage(image.AsView(), ct);
                    return new DocumentResult(string.Join("\n", lines.Select(l => l.Result.Text)), "Completed");
                }
                var result = await ((OxrReader)m).RecognizeAsync(image.AsView(),
                    maxNewTokens: request.MaxNewTokens, cancellationToken: ct);
                return new DocumentResult(result.Content, result.Termination.ToString());
            })).Produces<DocumentResult>().WithSummary("整页识别，仅 OXR 使用 maxNewTokens，范围 1–256，默认 128");
    }
}
