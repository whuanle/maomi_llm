using System.Text.Json;
using Maomi.LLM.Runtime;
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
using Maomi.LLM.Runtime.Models.Ocr.Pleias;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.QingYi;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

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
        "indra-ocr" => new("ocr/document", IndraRuntime.Load, "ocr/line", "ocr/detect"),
        "pleias-ocr" or "pleias-ocr-extended" =>
            new("ocr/document", (p, t) => PleiasRuntime.Load(p, cancellationToken: t)),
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
public sealed record DocumentResult(string Text, string Termination, string? Markdown = null, JsonElement? Document = null);
public sealed record Line(string Text, float Confidence);
public sealed record YoloDetectRequest(string Model, string Image, float? Confidence = null, float? Iou = null);
public sealed record YoloDetectionResponse(YoloBox[] Boxes);

internal static class Inference
{
    private static bool Valid(string? value, int max = 8192) =>
        value is { Length: > 0 } && value.Length <= max && !string.IsNullOrWhiteSpace(value);

    private static string Required(string? value, int max = 8192) =>
        Valid(value, max) ? value! : throw new ArgumentException();

    private static byte[] Encoded(ImageRequest request) =>
        request.Image is { Length: > 0 and <= 4194304 } bytes ? bytes : throw new ArgumentException();

    private static OcrImage Decode(ImageRequest request, CancellationToken token) =>
        OcrImage.Load(Encoded(request), token);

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

        api.MapPost("/classifications", (ClassificationRequest request, ModelService models, HttpContext context) =>
            models.RunDecision(request.Model, "classifications", context,
                Valid(request.Input) && request.Labels is { Length: >= 2 and <= 26 }
                    && request.Labels.All(label => Valid(label, 256)),
                (dispatcher, model) => dispatcher.Classify(model, request, context.RequestAborted)))
            .Produces<Classification>().Produces(429).WithSummary("从候选标签中选择分类");

        api.MapPost("/decisions", (DecisionRequest request, ModelService models, HttpContext context) =>
            models.RunDecision(request.Model, "decisions", context, Valid(request.Evidence) && Valid(request.Question),
                (dispatcher, model) => dispatcher.Decide(model, request, context.RequestAborted)))
            .Produces<Decision>().Produces(429).WithSummary("根据证据回答是非问题");

        api.MapPost("/ocr/line", (ImageRequest request, ModelService models, HttpContext context, CancellationToken ct) =>
            models.RunOcr(request.Model, "ocr/line", context, (m, _) =>
            {
                var line = ((IOcrRecognitionSession)m).Recognize(Decode(request, ct), ct);
                return new Line(line.Text, line.MeanConfidence);
            })).Produces<Line>().Produces(429).Produces(504).WithSummary("识别单行文字，image 为图片的 Base64 编码");

        static Task<IResult> Detect(string model, ReadOnlyMemory<byte> bytes, ModelService models, HttpContext context) =>
            models.RunOcr(model, "ocr/detect", context, (m, singleThread) =>
            {
                if (bytes.Length is < 1 or > 4194304) throw new ArgumentException();
                var ct = context.RequestAborted;
                if (m is TinyDetectors.Worker worker)
                    return worker.Detect(bytes.Span, singleThread, ct);
                var image = OcrImage.LoadEncoded(bytes.Span, ct);
                if (m is IndraReader indra)
                    return indra.Detect(image.AsView(), ct)
                        .Select(b => new PpOcrV6Box(b.X, b.Y, b.Width, b.Height, b.Score)).ToArray();
                var detector = (PpOcrV6Detector)m;
                return (singleThread ? detector.DetectSingleThread(image.AsView(), ct)
                    : detector.Detect(image.AsView(), ct)).ToArray();
            });

        api.MapPost("/ocr/detect", (ImageRequest request, ModelService models, HttpContext context) =>
            Detect(request.Model, request.Image, models, context))
            .Produces<PpOcrV6Box[]>().Produces(429).Produces(504).WithSummary("检测文字区域，返回原图像素坐标");

        var uploads = new OcrUpload();
        api.MapPost("/ocr/detect/raw", (string model, ModelService models, HttpContext context) =>
            uploads.Read(context.Request, data => Detect(model, data, models, context)))
            .Accepts<Stream>("application/octet-stream", "image/png", "image/jpeg")
            .Produces<PpOcrV6Box[]>().Produces(400).Produces(411).Produces(413).Produces(415).Produces(429).Produces(504)
            .WithSummary("直接上传最多 4 MiB 的图片，按 model 参数检测文字区域");

        api.MapPost("/ocr/document", (ImageRequest request, ModelService models, CancellationToken ct) =>
            models.Run(request.Model, "ocr/document", ct, m =>
            {
                var image = Decode(request, ct);
                if (m is PleiasReader pleias)
                {
                    var result = pleias.Recognize(image.AsView(), cancellationToken: ct);
                    return new DocumentResult(result.Markdown, "Completed", result.Markdown, result.Document);
                }
                var lines = ((IndraReader)m).RecognizePage(image.AsView(), ct);
                return new DocumentResult(string.Join("\n", lines.Select(l => l.Result.Text)), "Completed");
            })).Produces<DocumentResult>().WithSummary("整页识别");

        api.MapPost("/vision/detect", (YoloDetectRequest request, YoloModelService models, CancellationToken ct) =>
            models.Detect(request, ct))
            .WithMetadata(new YoloImageAdmission())
            .Produces<YoloDetectionResponse>().Produces(StatusCodes.Status400BadRequest)
            .Produces(StatusCodes.Status404NotFound).Produces<ApiError>(StatusCodes.Status409Conflict)
            .Produces(StatusCodes.Status429TooManyRequests)
            .WithSummary("使用本地 YOLO ONNX 模型检测目标，返回原图像素坐标");
    }
}
