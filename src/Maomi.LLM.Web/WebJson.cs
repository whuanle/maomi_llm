using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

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
[JsonSerializable(typeof(DocumentRequest))]
[JsonSerializable(typeof(DocumentResult))]
[JsonSerializable(typeof(Line))]
[JsonSerializable(typeof(PpOcrV6Box[]))]
internal partial class WebJson : JsonSerializerContext;
