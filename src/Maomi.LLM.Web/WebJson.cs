using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

public sealed record ApiError(string Message);

[JsonSourceGenerationOptions(System.Text.Json.JsonSerializerDefaults.Web)]
[JsonSerializable(typeof(ModelStatus[]))]
[JsonSerializable(typeof(ApiError))]
[JsonSerializable(typeof(EmbedRequest))]
[JsonSerializable(typeof(Embedding))]
[JsonSerializable(typeof(TranslateRequest))]
[JsonSerializable(typeof(TextResult))]
[JsonSerializable(typeof(ClassificationRequest))]
[JsonSerializable(typeof(Classification))]
[JsonSerializable(typeof(DecisionRequest))]
[JsonSerializable(typeof(Decision))]
[JsonSerializable(typeof(ImageRequest))]
[JsonSerializable(typeof(DocumentResult))]
[JsonSerializable(typeof(Line))]
[JsonSerializable(typeof(YoloDetectRequest))]
[JsonSerializable(typeof(YoloDetectionResponse))]
[JsonSerializable(typeof(PpOcrV6Box[]))]
internal partial class WebJson : JsonSerializerContext;
